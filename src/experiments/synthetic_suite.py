"""Shared-protocol comparison across the synthetic plant families.

Every method receives an identical categorical channel, hypothesis prior, probe
library, probe budget, recovery budget, and Stage-2 update rule.  Methods differ
only in which diagnostic trajectory they select and in what they do with the
observation.

Scored metrics:

``severity_crps``
    Continuous ranked probability score of the effectiveness posterior for the
    changed effector.  A proper scoring rule, so a confidently wrong posterior
    cannot win it.
``interval_coverage``
    Whether the 90% credible interval contains the realized effectiveness.
    Measures calibration rather than sharpness; a method can be sharp and
    badly calibrated, and this separates the two.
``compensation_error``
    ``|c * g - 1|`` for the correction ``c = E[g] / E[g^2]`` the policy adapter
    actually applies.  This is the error that reaches the plant.
``probes_to_confident``
    Diagnostic trajectories consumed before the 90% interval narrows below
    0.25, capped at the budget when never reached.  Measures how fast, not
    only how well.
``worst_mechanism_error``
    Largest posterior-mean effectiveness error over all dormant effectors.
    A robustness view: mean error hides a method that is confidently wrong
    about one mechanism.
"""

from __future__ import annotations

import numpy as np

from src.experiments.monitoring_common import (
    ALERT_THRESHOLD,
    CALIBRATION_GAIN,
    GAIN_GRID_SIZE,
    GAIN_MAX,
    GAIN_MIN,
    gain_observation_update,
    monitor_config,
)
from src.experiments.synthetic_plants import (
    FAMILIES,
    PlantFamily,
    pulse_commands,
    simulate,
)
from src.monitors import build_monitor
from src.monitors.base import RecoverySelectionContext
from src.mujoco_readiness.scoring import matched_signature_coordinate
from src.mujoco_readiness.stage2 import RecoveryState
from src.readiness.problem import (
    DormantBranchProblem,
    ProbeCandidate,
    ProbeObservation,
)


BIN_COUNT = 5
COORDINATE_NOISE = 0.06
CONFIDENT_WIDTH = 0.25
NO_CHANGE_PROBABILITY = 0.20
CALIBRATION_EPISODES = 60


def _coordinate(
    family: PlantFamily,
    effector: int,
    gains: np.ndarray,
    seed: int,
    references: dict[int, tuple[np.ndarray, np.ndarray]],
) -> float:
    nominal, calibrated = references[effector]
    actual = simulate(
        family,
        gains,
        pulse_commands(family, effector),
        np.random.default_rng(seed),
    )
    return float(matched_signature_coordinate(actual, nominal, calibrated))


def _references(family: PlantFamily) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Noiseless model predictions the agent holds for each probe."""
    references = {}
    for effector in family.dormant:
        commands = pulse_commands(family, effector)
        nominal_gains = np.ones(family.effectors, dtype=np.float64)
        calibrated_gains = nominal_gains.copy()
        calibrated_gains[effector] = CALIBRATION_GAIN
        references[effector] = (
            simulate(family, nominal_gains, commands, None),
            simulate(family, calibrated_gains, commands, None),
        )
    return references


def calibrate(family: PlantFamily) -> tuple[np.ndarray, np.ndarray]:
    """Shared bin edges and categorical channel, identical for every method."""
    references = _references(family)
    hypotheses = family.effectors + 1
    raw = np.zeros(
        (len(family.dormant), hypotheses, CALIBRATION_EPISODES),
        dtype=np.float64,
    )
    for position, probe in enumerate(family.dormant):
        for episode in range(CALIBRATION_EPISODES):
            seed = 505_000 + 31 * episode
            nominal = np.ones(family.effectors, dtype=np.float64)
            raw[position, 0, episode] = _coordinate(
                family,
                probe,
                nominal,
                seed,
                references,
            )
            for changed in family.dormant:
                gains = nominal.copy()
                gains[changed] = CALIBRATION_GAIN
                raw[position, changed + 1, episode] = _coordinate(
                    family,
                    probe,
                    gains,
                    seed,
                    references,
                )
            raw[position, family.current_effector + 1, episode] = raw[
                position,
                0,
                episode,
            ]
    edges = np.zeros((len(family.dormant), BIN_COUNT - 1), dtype=np.float64)
    channel = np.zeros(
        (len(family.dormant), hypotheses, BIN_COUNT),
        dtype=np.float64,
    )
    for position, probe in enumerate(family.dormant):
        mixture = np.concatenate((raw[position, 0], raw[position, probe + 1]))
        edges[position] = np.quantile(
            mixture,
            np.linspace(0.0, 1.0, BIN_COUNT + 1)[1:-1],
        )
        for hypothesis in range(hypotheses):
            bins = np.searchsorted(
                edges[position],
                raw[position, hypothesis],
                side="right",
            )
            counts = np.bincount(bins, minlength=BIN_COUNT) + 1.0
            channel[position, hypothesis] = counts / counts.sum()
    return edges, channel


def build_problem(family: PlantFamily, channel: np.ndarray) -> DormantBranchProblem:
    probabilities = np.zeros(family.effectors, dtype=np.float64)
    probabilities[list(family.dormant)] = 1.0 / len(family.dormant)
    probes = tuple(
        ProbeCandidate(
            index=position,
            mechanism=probe,
            length=family.horizon,
            cost=0.01 * family.horizon,
            nominal_probabilities=tuple(channel[position, 0]),
            changed_probabilities=tuple(channel[position, probe + 1]),
        )
        for position, probe in enumerate(family.dormant)
    )
    problem = DormantBranchProblem(
        num_mechanisms=family.effectors,
        current_mechanism=family.current_effector,
        change_probabilities=probabilities,
        task_probabilities=probabilities.copy(),
        task_severities=np.asarray(
            [
                0.0 if index == family.current_effector else 1.0
                for index in range(family.effectors)
            ],
            dtype=np.float64,
        ),
        no_change_probability=NO_CHANGE_PROBABILITY,
        probes=probes,
        decision_thresholds=np.full(family.effectors, 0.5),
        passive_positive_if_nominal=0.05,
        passive_positive_if_changed=0.95,
        change_episode_min=4,
        change_episode_max=7,
        reveal_episode_min=18,
        reveal_episode_max=22,
        minimum_reveal_gap=10,
        probe_hypothesis_probabilities=channel,
        changed_gain=CALIBRATION_GAIN,
        gain_coordinate_scales=np.full(family.effectors, COORDINATE_NOISE),
    )
    problem.validate()
    return problem


def _interval(support: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Equal-tailed 90% credible interval of a discrete posterior."""
    order = np.argsort(support)
    points = support[order]
    cumulative = np.cumsum(probabilities[order])
    low = float(points[int(np.searchsorted(cumulative, 0.05))])
    high = float(points[min(int(np.searchsorted(cumulative, 0.95)), len(points) - 1)])
    return low, high


def _crps(support: np.ndarray, probabilities: np.ndarray, truth: float) -> float:
    weights = probabilities / max(float(probabilities.sum()), 1.0e-12)
    first = float(weights @ np.abs(support - truth))
    spread = float(weights @ np.abs(support[:, None] - support[None, :]) @ weights)
    return first - 0.5 * spread


def _predictive(state: RecoveryState, mechanism: int) -> tuple[np.ndarray, np.ndarray]:
    """Effectiveness distribution for one effector, including the no-fault mass."""
    support = np.concatenate(([1.0], state.fault_gain_support))
    fault = float(state.fault_probabilities[mechanism])
    probabilities = np.concatenate(
        ([1.0 - fault], fault * state.conditional_gain_probabilities[mechanism])
    )
    return support, probabilities / probabilities.sum()


def evaluate_job(
    family_name: str,
    method: str,
    seed: int,
    *,
    trials: int,
    true_gain: float,
    stage2_budget: int,
    edges: np.ndarray,
    channel: np.ndarray,
) -> dict[str, float]:
    family = FAMILIES[family_name]
    problem = build_problem(family, channel)
    configuration = monitor_config(method)
    references = _references(family)
    mechanisms = np.asarray(family.dormant, dtype=np.int64)

    rows: list[dict[str, float]] = []
    for trial in range(trials):
        rng = np.random.default_rng(seed * 1_000_003 + trial)
        hypothesis = 0
        if rng.random() >= NO_CHANGE_PROBABILITY:
            hypothesis = (
                int(rng.choice(problem.num_mechanisms, p=problem.change_probabilities))
                + 1
            )
        change_episode = int(rng.integers(4, 8))
        reveal_episode = int(rng.integers(18, 23))
        monitor = build_monitor(configuration, problem, seed * 100_003 + trial)

        probe_count = 0
        confident_after = float("nan")
        for episode in range(reveal_episode):
            active = hypothesis if episode >= change_episode else 0
            monitor.begin_episode(episode, active)
            monitor.observe(
                ProbeObservation(
                    episode=episode,
                    mechanism=family.current_effector,
                    outcome=int(rng.random() < 0.05),
                    cost=0.0,
                    kind="passive",
                )
            )
            selected = monitor.select_probe(episode)
            if selected is None:
                continue
            candidate = problem.probes[selected]
            gains = np.ones(family.effectors, dtype=np.float64)
            if active > 0:
                gains[active - 1] = true_gain
            coordinate = _coordinate(
                family,
                candidate.mechanism,
                gains,
                seed * 10_000_000 + trial * 10_000 + episode,
                references,
            )
            monitor.observe(
                ProbeObservation(
                    episode=episode,
                    mechanism=candidate.mechanism,
                    outcome=int(
                        np.searchsorted(edges[selected], coordinate, side="right")
                    ),
                    cost=candidate.cost,
                    kind="probe",
                    probe_index=selected,
                    continuous_value=coordinate,
                )
            )
            probe_count += 1

        support = RecoveryState.gain_support(
            GAIN_MIN,
            GAIN_MAX,
            GAIN_GRID_SIZE,
            CALIBRATION_GAIN,
        )
        state = RecoveryState.from_stage1(
            monitor.hypothesis_probabilities(),
            problem.num_mechanisms,
            problem.current_mechanism,
            GAIN_MIN,
            GAIN_MAX,
            GAIN_GRID_SIZE,
            CALIBRATION_GAIN,
            conditional_gain_probabilities=monitor.stage2_gain_prior(support),
        )

        def confident(recovery_state: RecoveryState) -> bool:
            if hypothesis <= 0:
                return True
            points, weights = _predictive(recovery_state, hypothesis - 1)
            low, high = _interval(points, weights)
            return (high - low) <= CONFIDENT_WIDTH

        if confident(state):
            confident_after = float(probe_count)

        recovery_count = 0
        alerted = bool(np.any(monitor.changed_probabilities() > ALERT_THRESHOLD))
        for step in range(stage2_budget if alerted else 0):
            mean, second = state.gain_moments()
            variance = np.maximum(0.0, second - np.square(mean))
            context = RecoverySelectionContext(
                information_value=variance[mechanisms],
                task_information_value=(
                    variance[mechanisms] * problem.task_probabilities[mechanisms]
                ),
                control_risk=(
                    variance[mechanisms] * problem.future_weights[mechanisms]
                ),
                costs=np.full(len(mechanisms), 0.08),
            )
            selected = monitor.select_recovery_probe(context, step)
            if selected is None:
                break
            mechanism = int(mechanisms[selected])
            gains = np.ones(family.effectors, dtype=np.float64)
            if hypothesis > 0:
                gains[hypothesis - 1] = true_gain
            coordinate = _coordinate(
                family,
                mechanism,
                gains,
                seed * 10_000_000 + trial * 10_000 + 9_000 + 137 * step,
                references,
            )
            gain_observation_update(
                state,
                mechanism,
                float(1.0 - coordinate * (1.0 - CALIBRATION_GAIN)),
                COORDINATE_NOISE,
            )
            recovery_count += 1
            if not np.isfinite(confident_after) and confident(state):
                confident_after = float(probe_count + recovery_count)

        mean, second = state.gain_moments()
        corrections = mean / np.maximum(second, 1.0e-8)
        truth = np.ones(family.effectors, dtype=np.float64)
        if hypothesis > 0:
            truth[hypothesis - 1] = true_gain

        if hypothesis > 0:
            changed = hypothesis - 1
            points, weights = _predictive(state, changed)
            low, high = _interval(points, weights)
            row = {
                "severity_crps": _crps(points, weights, true_gain),
                "interval_coverage": float(low <= true_gain <= high),
                "compensation_error": abs(
                    float(corrections[changed]) * true_gain - 1.0
                ),
                "probes_to_confident": (
                    confident_after
                    if np.isfinite(confident_after)
                    else float(probe_count + recovery_count + 1)
                ),
                "worst_mechanism_error": float(
                    np.max(np.abs(mean[mechanisms] - truth[mechanisms]))
                ),
                # Diagnostic, added after the scored metrics: coverage alone
                # cannot separate a well-calibrated posterior from a uselessly
                # wide one, so the interval width is recorded beside it.
                "interval_width": high - low,
            }
        else:
            row = {
                "severity_crps": float("nan"),
                "interval_coverage": float("nan"),
                "compensation_error": float("nan"),
                "probes_to_confident": float("nan"),
                "worst_mechanism_error": float(
                    np.max(np.abs(mean[mechanisms] - truth[mechanisms]))
                ),
                "interval_width": float("nan"),
            }
        row["probe_count"] = float(probe_count)
        row["recovery_count"] = float(recovery_count)
        rows.append(row)

    summary: dict[str, float] = {
        "family": family_name,
        "method": method,
        "seed": float(seed),
        "true_gain": true_gain,
        "stage2_budget": float(stage2_budget),
        "trials": float(trials),
    }
    for key in (
        "severity_crps",
        "interval_coverage",
        "compensation_error",
        "probes_to_confident",
        "worst_mechanism_error",
        "interval_width",
        "probe_count",
        "recovery_count",
    ):
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        summary[key] = float(finite.mean()) if len(finite) else float("nan")
    return summary
