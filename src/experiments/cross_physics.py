from __future__ import annotations

import json
import math
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from src.experiments.aggregate import (
    aggregate_experiment,
    write_ablation_report,
    write_ranking_report,
)
from src.experiments.monitoring_common import (
    CALIBRATION_GAIN,
    CERTIFICATE_ALPHA,
    ALERT_THRESHOLD,
    GAIN_GRID_SIZE,
    GAIN_MAX,
    GAIN_MIN,
    MINIMUM_RETURN,
    discrete_crps,
    gain_observation_update as _gain_observation_update,
    monitor_config as _monitor_config,
)
from src.experiments.specs import TABLE1_METHODS, ExperimentSpec, Setting
from src.monitors import build_monitor
from src.monitors.base import RecoverySelectionContext
from src.mujoco_readiness.scoring import matched_signature_coordinate
from src.mujoco_readiness.simulation import normalized_tracking_error
from src.mujoco_readiness.stage2 import RecoveryState, weighted_return_lower_bound
from src.readiness.problem import (
    DormantBranchProblem,
    ProbeCandidate,
    ProbeObservation,
)
from utils.io import write_csv, write_json


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_ROOT = REPOSITORY_ROOT / "artifacts" / "shared" / "cross_physics"
BIN_COUNT = 5
COORDINATE_NOISE = 0.04
STAGE2_BUDGET = 1


@dataclass(frozen=True)
class BackendDefinition:
    gym_id: str
    kwargs: dict[str, Any]
    action_dim: int
    current: int
    candidates: tuple[int, ...]
    horizon: int
    warmup_steps: int = 0


BACKENDS = {
    "bipedal_walker": BackendDefinition(
        gym_id="BipedalWalker-v3",
        kwargs={},
        action_dim=4,
        current=0,
        candidates=(1, 2, 3),
        horizon=8,
    ),
    # BipedalWalker applies `sign(a) * MOTORS_TORQUE * clip(|a|, 0, 1)`, so
    # actuator effectiveness enters the physics continuously. The hardcore
    # terrain is the same actuation model under a harder task distribution.
    "bipedal_walker_hardcore": BackendDefinition(
        gym_id="BipedalWalkerHardcore-v3",
        kwargs={},
        action_dim=4,
        current=0,
        candidates=(1, 2, 3),
        horizon=8,
    ),
    "car_racing": BackendDefinition(
        gym_id="CarRacing-v3",
        kwargs={"continuous": True},
        action_dim=3,
        current=1,
        candidates=(0, 2),
        horizon=8,
        warmup_steps=24,
    ),
}


def _make_env(definition: BackendDefinition) -> gym.Env:
    try:
        return gym.make(definition.gym_id, **definition.kwargs)
    except gym.error.DependencyNotInstalled as error:
        raise RuntimeError(
            "This experiment requires Gymnasium Box2D: pip install -e ."
        ) from error


def _flat_observation(observation: Any) -> np.ndarray:
    array = np.asarray(observation)
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.0
    else:
        array = array.astype(np.float32)
    if array.size and float(np.max(np.abs(array))) > 255.0:
        array = np.tanh(array / 100.0)
    return array.reshape(-1)


def _warmup_actions(definition: BackendDefinition) -> np.ndarray:
    actions = np.zeros(
        (definition.warmup_steps, definition.action_dim),
        dtype=np.float32,
    )
    if definition.gym_id.startswith("CarRacing"):
        actions[:, definition.current] = 0.65
    return actions


def _actions(
    definition: BackendDefinition,
    mechanism: int,
    *,
    future: bool = False,
) -> np.ndarray:
    horizon = definition.horizon + (4 if future else 0)
    actions = np.zeros((horizon, definition.action_dim), dtype=np.float32)
    if definition.gym_id.startswith("CarRacing"):
        if mechanism == 0:
            actions[: horizon // 2, mechanism] = 0.65
            actions[horizon // 2 :, mechanism] = -0.65
        elif mechanism == 1:
            actions[:, mechanism] = 0.65
        else:
            actions[:, mechanism] = 0.80
    else:
        split = max(1, horizon // 2)
        actions[:split, mechanism] = 0.55
        actions[split:, mechanism] = -0.55
    return actions


def _rollout(
    env: gym.Env,
    definition: BackendDefinition,
    seed: int,
    actions: np.ndarray,
    gains: np.ndarray,
) -> np.ndarray:
    observation, _ = env.reset(seed=seed)
    for warmup in _warmup_actions(definition):
        observation, _, terminated, truncated, _ = env.step(warmup)
        if terminated or truncated:
            observation, _ = env.reset(seed=seed)
    observations = [_flat_observation(observation)]
    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)
    for action in actions:
        applied = np.clip(action * gains, low, high)
        observation, _, terminated, truncated, _ = env.step(applied)
        observations.append(_flat_observation(observation))
        if terminated or truncated:
            while len(observations) < len(actions) + 1:
                observations.append(observations[-1].copy())
            break
    return np.asarray(observations, dtype=np.float32)


def _coordinate(
    env: gym.Env,
    definition: BackendDefinition,
    seed: int,
    mechanism: int,
    true_gains: np.ndarray,
    rng: np.random.Generator,
) -> float:
    actions = _actions(definition, mechanism)
    nominal_gains = np.ones(definition.action_dim, dtype=np.float32)
    calibration_gains = nominal_gains.copy()
    calibration_gains[mechanism] = CALIBRATION_GAIN
    nominal = _rollout(
        env,
        definition,
        seed,
        actions,
        nominal_gains,
    )
    calibrated = _rollout(
        env,
        definition,
        seed,
        actions,
        calibration_gains,
    )
    actual = _rollout(
        env,
        definition,
        seed,
        actions,
        true_gains,
    )
    value = matched_signature_coordinate(
        actual,
        nominal,
        calibrated,
    )
    return float(value + rng.normal(0.0, COORDINATE_NOISE))


def _calibration_path(environment: str) -> Path:
    return CALIBRATION_ROOT / f"{environment}.npz"


def _load_or_create_calibration(
    environment: str,
    *,
    smoke: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = _calibration_path(environment)
    definition = BACKENDS[environment]
    if path.exists() and not smoke:
        with np.load(path) as payload:
            return (
                payload["edges"].astype(np.float64),
                payload["channel"].astype(np.float64),
                payload["scales"].astype(np.float64),
            )
    env = _make_env(definition)
    episodes = 4 if smoke else 40
    rng = np.random.default_rng(8_100 + definition.action_dim)
    hypothesis_count = definition.action_dim + 1
    raw = np.zeros(
        (
            len(definition.candidates),
            hypothesis_count,
            episodes,
        ),
        dtype=np.float64,
    )
    try:
        for probe_position, probe in enumerate(definition.candidates):
            for episode in range(episodes):
                seed = 810_000 + episode
                nominal = np.ones(definition.action_dim, dtype=np.float32)
                raw[probe_position, 0, episode] = _coordinate(
                    env,
                    definition,
                    seed,
                    probe,
                    nominal,
                    rng,
                )
                for changed in definition.candidates:
                    gains = nominal.copy()
                    gains[changed] = CALIBRATION_GAIN
                    raw[probe_position, changed + 1, episode] = _coordinate(
                        env,
                        definition,
                        seed,
                        probe,
                        gains,
                        rng,
                    )
                # The current-actuator fault has zero support.
                raw[
                    probe_position,
                    definition.current + 1,
                    episode,
                ] = raw[probe_position, 0, episode]
    finally:
        env.close()
    edges = np.zeros(
        (len(definition.candidates), BIN_COUNT - 1),
        dtype=np.float64,
    )
    channel = np.zeros(
        (
            len(definition.candidates),
            hypothesis_count,
            BIN_COUNT,
        ),
        dtype=np.float64,
    )
    scales = np.full(definition.action_dim, COORDINATE_NOISE)
    for position, mechanism in enumerate(definition.candidates):
        mixture = np.concatenate(
            (
                raw[position, 0],
                raw[position, mechanism + 1],
            )
        )
        edges[position] = np.quantile(
            mixture,
            np.linspace(0.0, 1.0, BIN_COUNT + 1)[1:-1],
        )
        for hypothesis in range(hypothesis_count):
            bins = np.searchsorted(
                edges[position],
                raw[position, hypothesis],
                side="right",
            )
            counts = np.bincount(bins, minlength=BIN_COUNT) + 1.0
            channel[position, hypothesis] = counts / counts.sum()
    if not smoke:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            edges=edges,
            channel=channel,
            scales=scales,
        )
    return edges, channel, scales


def _build_problem(
    environment: str,
    channel: np.ndarray,
    scales: np.ndarray,
) -> DormantBranchProblem:
    definition = BACKENDS[environment]
    probabilities = np.zeros(definition.action_dim, dtype=np.float64)
    probabilities[list(definition.candidates)] = 1.0 / len(
        definition.candidates
    )
    probes = tuple(
        ProbeCandidate(
            index=position,
            mechanism=mechanism,
            length=definition.horizon,
            cost=0.01 * definition.horizon,
            nominal_probabilities=tuple(channel[position, 0]),
            changed_probabilities=tuple(
                channel[position, mechanism + 1]
            ),
        )
        for position, mechanism in enumerate(definition.candidates)
    )
    problem = DormantBranchProblem(
        num_mechanisms=definition.action_dim,
        current_mechanism=definition.current,
        change_probabilities=probabilities,
        task_probabilities=probabilities.copy(),
        task_severities=np.asarray(
            [
                0.0 if index == definition.current else 1.0
                for index in range(definition.action_dim)
            ],
            dtype=np.float64,
        ),
        no_change_probability=0.20,
        probes=probes,
        decision_thresholds=np.full(definition.action_dim, 0.5),
        passive_positive_if_nominal=0.05,
        passive_positive_if_changed=0.95,
        change_episode_min=5,
        change_episode_max=8,
        reveal_episode_min=20,
        reveal_episode_max=24,
        minimum_reveal_gap=10,
        probe_hypothesis_probabilities=channel,
        changed_gain=CALIBRATION_GAIN,
        gain_coordinate_scales=scales,
    )
    problem.validate()
    return problem


SETTING_PARAMETERS = {
    "changed_gain": None,
    "stage2_budget": float(STAGE2_BUDGET),
}


def _setting_parameters(setting: Setting) -> dict[str, float]:
    """Resolve the `cross_physics.*` overrides declared by one setting."""
    values = dict(SETTING_PARAMETERS)
    for override in setting.overrides:
        if not override.startswith("cross_physics."):
            continue
        name, raw = override.removeprefix("cross_physics.").split("=", 1)
        if name not in values:
            raise ValueError(f"Unknown cross-physics parameter: {name}")
        values[name] = float(raw)
    if values["changed_gain"] is None:
        raise ValueError(
            f"{setting.slug} does not define cross_physics.changed_gain"
        )
    budget = float(values["stage2_budget"])
    if budget < 0.0 or budget != int(budget):
        raise ValueError(
            "cross_physics.stage2_budget must be a non-negative integer "
            "number of recovery trajectories."
        )
    return values


def _task_metrics(
    env: gym.Env,
    definition: BackendDefinition,
    problem: DormantBranchProblem,
    state: RecoveryState,
    true_hypothesis: int,
    true_gain: float,
    seed: int,
    deployment: list[dict[str, float]] | None = None,
) -> dict[str, float]:
    gain_mean, gain_second = state.gain_moments()
    corrections = gain_mean / np.maximum(gain_second, 1.0e-8)
    true_gains = np.ones(definition.action_dim, dtype=np.float32)
    if true_hypothesis > 0:
        true_gains[true_hypothesis - 1] = true_gain
    weighted_regret = 0.0
    weighted_return = 0.0
    coverage = 0.0
    accepted_mass = 0.0
    accepted_regret = 0.0
    violation_mass = 0.0
    overcompensated_mass = 0.0
    changed_return = float("nan")
    changed_gain_error = float("nan")
    changed_gain_crps = float("nan")
    for mechanism in definition.candidates:
        actions = _actions(definition, mechanism, future=True)
        nominal_gains = np.ones(definition.action_dim, dtype=np.float32)
        target = _rollout(
            env,
            definition,
            seed + 100 * mechanism,
            actions,
            nominal_gains,
        )
        fault_probability = float(state.fault_probabilities[mechanism])
        conditional = state.conditional_gain_probabilities[mechanism]
        support = state.fault_gain_support
        posterior_returns = np.concatenate(
            (
                [
                    math.exp(
                        -4.0 * (corrections[mechanism] - 1.0) ** 2
                    )
                ],
                np.exp(
                    -4.0
                    * np.square(
                        support * corrections[mechanism] - 1.0
                    )
                ),
            )
        )
        posterior_probabilities = np.concatenate(
            (
                [1.0 - fault_probability],
                fault_probability * conditional,
            )
        )
        _, lcb = weighted_return_lower_bound(
            posterior_returns,
            posterior_probabilities,
            CERTIFICATE_ALPHA,
        )
        ready = bool(lcb >= MINIMUM_RETURN)
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)

        def _return(corrected: bool) -> float:
            candidate_actions = actions.copy()
            if corrected:
                candidate_actions[:, mechanism] *= corrections[mechanism]
            achieved = _rollout(
                env,
                definition,
                seed + 100 * mechanism,
                np.clip(candidate_actions, low, high),
                true_gains,
            )
            error = min(normalized_tracking_error(achieved, target), 10.0)
            return float(math.exp(-error))

        # Both branches are evaluated so that the risk-coverage curve can be
        # swept over acceptance thresholds offline from a single run. Only the
        # branch the certificate actually selects enters the reported metrics.
        accepted_return = _return(True)
        fallback_return = _return(False)
        task_return = accepted_return if ready else fallback_return
        weight = float(problem.task_probabilities[mechanism])
        if deployment is not None:
            deployment.append(
                {
                    "mechanism": float(mechanism),
                    "weight": weight,
                    "lower_bound": float(lcb),
                    "accepted_return": accepted_return,
                    "fallback_return": fallback_return,
                    "ready": float(ready),
                    "is_changed": float(true_hypothesis == mechanism + 1),
                }
            )
        weighted_regret += weight * (1.0 - task_return)
        weighted_return += weight * task_return
        coverage += weight * float(ready)
        if ready:
            accepted_mass += weight
            accepted_regret += weight * (1.0 - task_return)
            violation_mass += weight * float(task_return < lcb)
            # The applied effectiveness is correction x realized gain. Above
            # one means the compensation overshot the true actuator loss.
            applied = corrections[mechanism] * float(true_gains[mechanism])
            overcompensated_mass += weight * float(applied > 1.05)
        if true_hypothesis == mechanism + 1:
            changed_return = task_return
            changed_gain_error = abs(
                float(gain_mean[mechanism]) - true_gain
            )
            changed_gain_crps = discrete_crps(
                np.concatenate(([1.0], state.fault_gain_support)),
                np.concatenate(
                    (
                        [1.0 - float(state.fault_probabilities[mechanism])],
                        float(state.fault_probabilities[mechanism])
                        * state.conditional_gain_probabilities[mechanism],
                    )
                ),
                true_gain,
            )
    return {
        "overall_regret": weighted_regret,
        "changed_task_deployed_return": changed_return,
        "stage2_changed_gain_error_after": changed_gain_error,
        "gain_posterior_crps": changed_gain_crps,
        "stage2_readiness_coverage": coverage,
        "stage2_accepted_task_mass": accepted_mass,
        "stage2_accepted_regret_mass": accepted_regret,
        "stage2_certificate_violation_mass": violation_mass,
        "stage2_overcompensated_mass": overcompensated_mass,
        "selective_future_return": weighted_return,
    }


def _finite_mean(rows: list[dict[str, float]], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else float("nan")


def _has_complete_summary(path: Path, expected_trials: int) -> bool:
    if not path.exists():
        return False
    summary = json.loads(path.read_text(encoding="utf-8"))
    return int(summary.get("trials", 0)) >= expected_trials


def _evaluate_job(
    spec: ExperimentSpec,
    environment: str,
    setting: Setting,
    method: str,
    seed: int,
    trials: int,
    output: Path,
    *,
    smoke: bool,
) -> None:
    definition = BACKENDS[environment]
    edges, channel, scales = _load_or_create_calibration(
        environment,
        smoke=smoke,
    )
    problem = _build_problem(environment, channel, scales)
    monitor_cfg = _monitor_config(method)
    parameters = _setting_parameters(setting)
    true_gain = float(parameters["changed_gain"])
    stage2_budget = int(parameters["stage2_budget"])
    env = _make_env(definition)
    rows: list[dict[str, float]] = []
    deployment: list[dict[str, float]] = []
    try:
        for trial in range(trials):
            rng = np.random.default_rng(seed * 1_000_003 + trial)
            true_hypothesis = 0
            if rng.random() >= problem.no_change_probability:
                true_hypothesis = (
                    int(
                        rng.choice(
                            problem.num_mechanisms,
                            p=problem.change_probabilities,
                        )
                    )
                    + 1
                )
            changed_mechanism = true_hypothesis - 1
            change_episode = int(rng.integers(5, 9))
            reveal_episode = int(rng.integers(20, 25))
            monitor = build_monitor(
                monitor_cfg,
                problem,
                seed * 100_003 + trial,
            )
            first_detection: int | None = None
            false_alarm = False
            probe_count = 0
            for episode in range(reveal_episode):
                active_hypothesis = (
                    true_hypothesis if episode >= change_episode else 0
                )
                monitor.begin_episode(episode, active_hypothesis)
                monitor.observe(
                    ProbeObservation(
                        episode=episode,
                        mechanism=definition.current,
                        outcome=int(rng.random() < 0.05),
                        cost=0.0,
                        kind="passive",
                    )
                )
                selected = monitor.select_probe(episode)
                if selected is not None:
                    candidate = problem.probes[selected]
                    gains = np.ones(
                        definition.action_dim,
                        dtype=np.float32,
                    )
                    if active_hypothesis > 0:
                        gains[active_hypothesis - 1] = true_gain
                    coordinate = _coordinate(
                        env,
                        definition,
                        seed * 10_000_000
                        + trial * 10_000
                        + episode,
                        candidate.mechanism,
                        gains,
                        rng,
                    )
                    outcome = int(
                        np.searchsorted(
                            edges[selected],
                            coordinate,
                            side="right",
                        )
                    )
                    monitor.observe(
                        ProbeObservation(
                            episode=episode,
                            mechanism=candidate.mechanism,
                            outcome=outcome,
                            cost=candidate.cost,
                            kind="probe",
                            probe_index=selected,
                            continuous_value=coordinate,
                        )
                    )
                    probe_count += 1
                probabilities = monitor.changed_probabilities()
                any_alarm = bool(
                    np.any(probabilities > ALERT_THRESHOLD)
                )
                false_alarm = false_alarm or (
                    episode < change_episode and any_alarm
                )
                if (
                    changed_mechanism >= 0
                    and episode >= change_episode
                    and first_detection is None
                    and probabilities[changed_mechanism] > ALERT_THRESHOLD
                ):
                    first_detection = episode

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
                conditional_gain_probabilities=monitor.stage2_gain_prior(
                    support
                ),
            )
            recovery_count = 0
            alerted = bool(
                np.any(monitor.changed_probabilities() > ALERT_THRESHOLD)
            )
            mechanisms = np.asarray(definition.candidates, dtype=np.int64)
            # Each recovery step re-reads the current gain moments, so a method
            # that already knows the severity spends its next trajectory
            # elsewhere. This is what makes the budget curve informative.
            for step in range(stage2_budget if alerted else 0):
                gain_mean, gain_second = state.gain_moments()
                variance = np.maximum(
                    0.0,
                    gain_second - np.square(gain_mean),
                )
                context = RecoverySelectionContext(
                    information_value=variance[mechanisms],
                    task_information_value=(
                        variance[mechanisms]
                        * problem.task_probabilities[mechanisms]
                    ),
                    control_risk=(
                        variance[mechanisms]
                        * problem.future_weights[mechanisms]
                    ),
                    costs=np.full(len(mechanisms), 0.08),
                )
                selected = monitor.select_recovery_probe(context, step)
                if selected is None:
                    break
                mechanism = int(mechanisms[selected])
                gains = np.ones(
                    definition.action_dim,
                    dtype=np.float32,
                )
                if true_hypothesis > 0:
                    gains[true_hypothesis - 1] = true_gain
                coordinate = _coordinate(
                    env,
                    definition,
                    seed * 10_000_000
                    + trial * 10_000
                    + 9_000
                    + 137 * step,
                    mechanism,
                    gains,
                    rng,
                )
                observed_gain = float(
                    1.0 - coordinate * (1.0 - CALIBRATION_GAIN)
                )
                _gain_observation_update(
                    state,
                    mechanism,
                    observed_gain,
                    COORDINATE_NOISE,
                )
                recovery_count += 1
            trial_deployment: list[dict[str, float]] = []
            task = _task_metrics(
                env,
                definition,
                problem,
                state,
                true_hypothesis,
                true_gain,
                seed * 1_000_003 + trial,
                deployment=trial_deployment,
            )
            for record in trial_deployment:
                record["trial"] = float(trial)
                deployment.append(record)
            belief = np.asarray(
                monitor.hypothesis_probabilities(),
                dtype=np.float64,
            )
            target_belief = np.zeros(len(belief), dtype=np.float64)
            target_belief[true_hypothesis] = 1.0
            location_brier = float(np.square(belief - target_belief).sum())
            localization_correct = float(int(belief.argmax()) == true_hypothesis)
            accepted = max(float(task["stage2_accepted_task_mass"]), 1.0e-12)
            trial_violation = (
                float(task["stage2_certificate_violation_mass"]) / accepted
            )
            trial_coverage = float(task["stage2_readiness_coverage"])
            rows.append(
                {
                    "trial": float(trial),
                    "has_change": float(true_hypothesis > 0),
                    "probe_count": float(probe_count),
                    "stage2_probe_count": float(recovery_count),
                    "location_brier": location_brier,
                    "localization_correct": localization_correct,
                    "safe_readiness_coverage": (
                        trial_coverage * float(trial_violation <= 0.10)
                    ),
                    "unsafe_ready": (
                        trial_coverage * float(trial_violation > 0.10)
                    ),
                    "probe_efficiency": (
                        localization_correct
                        / max(probe_count + recovery_count, 1)
                    ),
                    "abstained": 1.0 - trial_coverage,
                    "detected_before_reveal": (
                        float(first_detection is not None)
                        if true_hypothesis > 0
                        else float("nan")
                    ),
                    "detection_delay": (
                        float(first_detection - change_episode)
                        if first_detection is not None
                        else (
                            float(reveal_episode - change_episode)
                            if true_hypothesis > 0
                            else float("nan")
                        )
                    ),
                    "no_change_false_alarm": (
                        float(false_alarm)
                        if true_hypothesis == 0
                        else float("nan")
                    ),
                    **task,
                }
            )
    finally:
        env.close()
    accepted_mass = sum(row["stage2_accepted_task_mass"] for row in rows)
    violation_mass = sum(
        row["stage2_certificate_violation_mass"] for row in rows
    )
    accepted_regret_mass = sum(
        row["stage2_accepted_regret_mass"] for row in rows
    )
    overcompensated_mass = sum(
        row["stage2_overcompensated_mass"] for row in rows
    )
    regrets = np.asarray(
        [row["overall_regret"] for row in rows],
        dtype=np.float64,
    )
    regrets = regrets[np.isfinite(regrets)]
    summary = {
        "protocol_version": 2,
        "experiment_id": spec.experiment_id,
        "experiment_title": spec.title,
        "experiment_setting": setting.slug,
        "experiment_setting_label": setting.label,
        "environment": environment,
        "monitor": method,
        "baseline_family": str(monitor_cfg.family),
        "seed": seed,
        "trials": trials,
        "backend": "gymnasium_box2d",
        "calibration_gain": CALIBRATION_GAIN,
        "true_changed_gain": true_gain,
        "stage2_budget": stage2_budget,
        "overall_regret_mean": _finite_mean(rows, "overall_regret"),
        "changed_task_deployed_return_mean": _finite_mean(
            rows,
            "changed_task_deployed_return",
        ),
        "stage2_changed_gain_error_after_mean": _finite_mean(
            rows,
            "stage2_changed_gain_error_after",
        ),
        "detected_before_reveal_mean": _finite_mean(
            rows,
            "detected_before_reveal",
        ),
        "detection_delay_mean": _finite_mean(rows, "detection_delay"),
        "no_change_false_alarm_mean": _finite_mean(
            rows,
            "no_change_false_alarm",
        ),
        "overall_interaction_cost_mean": 0.08
        * (
            _finite_mean(rows, "probe_count")
            + _finite_mean(rows, "stage2_probe_count")
        ),
        "stage2_certificate_violation_rate": (
            violation_mass / accepted_mass
            if accepted_mass > 0.0
            else float("nan")
        ),
        # Severity quality: CRPS rewards a gain belief that is both correctly
        # centred and concentrated, which is what transport is supposed to buy.
        "gain_posterior_crps_mean": _finite_mean(rows, "gain_posterior_crps"),
        # Selective prediction: risk conditional on the certificate accepting.
        "selective_risk_mean": (
            accepted_regret_mass / accepted_mass
            if accepted_mass > 0.0
            else float("nan")
        ),
        "abstention_rate": _finite_mean(rows, "abstained"),
        "task_regret_cvar90": (
            float(regrets[regrets >= np.quantile(regrets, 0.90)].mean())
            if len(regrets)
            else float("nan")
        ),
        "overcompensation_rate": (
            overcompensated_mass / accepted_mass
            if accepted_mass > 0.0
            else float("nan")
        ),
        # Shared diagnostics, identical in definition to the native backend.
        "location_brier_mean": _finite_mean(rows, "location_brier"),
        "localization_accuracy": _finite_mean(rows, "localization_correct"),
        "safe_readiness_coverage_mean": _finite_mean(
            rows,
            "safe_readiness_coverage",
        ),
        "unsafe_ready_rate": _finite_mean(rows, "unsafe_ready"),
        "probe_efficiency_mean": _finite_mean(rows, "probe_efficiency"),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trials.csv", rows)
    write_csv(output / "deployment.csv", deployment)
    write_json(output / "summary.json", summary)


def run_cross_physics_suite(
    spec: ExperimentSpec,
    *,
    environments: tuple[str, ...],
    settings: tuple[Setting, ...],
    methods: tuple[str, ...],
    seeds: tuple[int, ...],
    smoke: bool,
    force: bool,
    dry_run: bool,
    keep_going: bool,
) -> None:
    root = REPOSITORY_ROOT / "artifacts" / spec.experiment_id
    trials = 3 if smoke else 50
    failures: list[dict[str, Any]] = []
    completed = 0
    skipped = 0
    for setting in settings:
        for environment in environments:
            for method in methods:
                for seed in seeds:
                    output = (
                        root
                        / setting.slug
                        / environment
                        / f"{environment}_{method}_seed{seed}"
                    )
                    print(
                        f"[{spec.experiment_id}] setting={setting.slug} "
                        f"env={environment} method={method} seed={seed}"
                    )
                    if dry_run:
                        print(output)
                        continue
                    if (
                        _has_complete_summary(
                            output / "summary.json",
                            trials,
                        )
                        and not force
                    ):
                        print(f"[skip] {output}")
                        skipped += 1
                        continue
                    try:
                        _evaluate_job(
                            spec,
                            environment,
                            setting,
                            method,
                            seed,
                            trials,
                            output,
                            smoke=smoke,
                        )
                        completed += 1
                    except Exception as error:
                        failures.append(
                            {
                                "setting": setting.slug,
                                "environment": environment,
                                "method": method,
                                "seed": seed,
                                "error": repr(error),
                                "traceback": traceback.format_exc(),
                            }
                        )
                        if not keep_going:
                            raise
    if dry_run:
        return
    aggregate = aggregate_experiment(
        spec.experiment_id,
        root,
        allowed_methods=spec.methods,
    )
    # The two controls are reported in the ablation file, not in the ranking.
    write_ranking_report(
        aggregate,
        experiment_id=spec.experiment_id,
        metric=spec.primary_metric,
        mode=spec.primary_mode,
        allowed_methods=TABLE1_METHODS,
    )
    write_ablation_report(aggregate, experiment_id=spec.experiment_id)
    if failures:
        write_json(root / "failures.json", {"failures": failures})
    print(
        f"{spec.experiment_id} finished: completed={completed}, "
        f"skipped={skipped}, failures={len(failures)}, aggregate={aggregate}"
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} jobs failed; see {root / 'failures.json'}"
        )
