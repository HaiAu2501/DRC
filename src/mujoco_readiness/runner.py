from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf
from tqdm import trange

from src.monitors import build_monitor
from src.monitors.base import RecoverySelectionContext
from src.mujoco_readiness.predictors import build_predictor
from src.mujoco_readiness.problem import build_monitor_problem
from src.mujoco_readiness.scoring import (
    matched_signature_coordinate,
    matched_signature_score,
)
from src.mujoco_readiness.simulation import (
    execute_trajectory,
    mechanism_sequence,
    normalized_tracking_error,
    prediction_error,
)
from src.mujoco_readiness.stage2 import (
    RecoveryState,
    Stage2Plan,
    adapt_task_actions,
    belief_entropy,
    build_stage2_plan,
    recovery_entropy,
)
from src.readiness.problem import ProbeObservation
from utils.envs import action_bounds, make_env, snapshot_env
from utils.io import json_scalar, write_csv, write_json
from utils.seed import seed_everything


def _finite_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = np.asarray(
        [
            float(row[key])
            for row in rows
            if key in row and np.isfinite(float(row[key]))
        ],
        dtype=np.float64,
    )
    return float(values.mean()) if len(values) else float("nan")


def _binary_auc(nominal: np.ndarray, changed: np.ndarray) -> float:
    comparisons = changed[:, None] - nominal[None, :]
    return float(
        np.mean(comparisons > 0.0)
        + 0.5 * np.mean(comparisons == 0.0)
    )


def _fit_binary_threshold(
    nominal: np.ndarray,
    changed: np.ndarray,
    false_positive_rate: float,
) -> tuple[float, bool]:
    if not 0.0 < false_positive_rate < 0.5:
        raise ValueError("Calibration false-positive rate must be in (0, 0.5).")
    raw_auc = _binary_auc(nominal, changed)
    higher_is_changed = raw_auc >= 0.5
    if higher_is_changed:
        threshold = np.quantile(
            nominal,
            1.0 - false_positive_rate,
            method="higher",
        )
    else:
        threshold = np.quantile(
            nominal,
            false_positive_rate,
            method="lower",
        )
    return float(threshold), higher_is_changed


def _is_positive(
    score: float,
    threshold: float,
    higher_is_changed: bool,
) -> int:
    return int(
        score > threshold
        if higher_is_changed
        else score < threshold
    )


def _score_bin(score: float, bin_edges: np.ndarray) -> int:
    return int(np.searchsorted(bin_edges, score, side="right"))


@dataclass(frozen=True)
class ProbeCalibration:
    bin_edges: np.ndarray
    nominal_distributions: np.ndarray
    changed_distributions: np.ndarray
    passive_thresholds: np.ndarray
    passive_higher_is_changed: np.ndarray
    raw_aucs: np.ndarray
    aucs: np.ndarray
    standardized_effects: np.ndarray
    false_positive_losses: np.ndarray
    false_negative_losses: np.ndarray
    decision_thresholds: np.ndarray
    hypothesis_probabilities: np.ndarray
    nominal_probe_return_losses: np.ndarray
    coordinate_nominal_centers: np.ndarray
    coordinate_changed_centers: np.ndarray
    coordinate_scales: np.ndarray
    real_trajectory_count: int
    real_transition_count: int
    model_rollout_count: int


@dataclass(frozen=True)
class Stage2Recovery:
    probe_count: int = 0
    probe_cost: float = 0.0
    probe_steps: int = 0
    probe_return_loss: float = 0.0
    model_rollouts: int = 0


def _calibrate_probe_channel(
    cfg: DictConfig,
    env,
    predictor,
    action_dim: int,
    seed: int,
) -> ProbeCalibration:
    """Calibrate every method under the same labelled real-transition budget.

    All methods receive a complete channel p(y | probe, fault), including
    cross-fault responses. The only method-specific object is the diagnostic
    scalar score. This prevents the proposed method from receiving richer
    fault-labelled calibration data than its baselines.
    """
    current = int(cfg.env.mechanisms.current)
    mechanisms = tuple(
        mechanism
        for mechanism in range(action_dim)
        if mechanism != current
    )
    nominal_scores = [[] for _ in range(action_dim)]
    changed_scores = [[] for _ in range(action_dim)]
    false_positive_losses = [[] for _ in range(action_dim)]
    false_negative_losses = [[] for _ in range(action_dim)]
    nominal_gains = np.ones(action_dim, dtype=np.float32)
    low, high = action_bounds(env)
    real_trajectory_count = 0
    real_transition_count = 0
    model_rollout_count = 0
    use_matched_score = (
        str(cfg.monitor.get("score", "")) == "matched_signature"
    )

    def run(snapshot, actions, gains):
        nonlocal real_trajectory_count, real_transition_count
        trajectory = execute_trajectory(env, snapshot, actions, gains)
        real_trajectory_count += 1
        real_transition_count += int(len(actions))
        return trajectory

    # Shared passive-score and mitigation-loss calibration. This block is
    # identical for every method and is independent of its diagnostic probes.
    decision_calibration_episodes = min(
        int(cfg.mujoco.calibration_episodes),
        int(cfg.mujoco.decision_calibration_episodes),
    )
    for episode in trange(
        int(cfg.mujoco.calibration_episodes),
        desc=f"calibrate:dynamics:{cfg.env.name}:{cfg.monitor.name}",
    ):
        observation, _ = env.reset(seed=seed + 700_001 + episode)
        snapshot = snapshot_env(env)
        for mechanism in range(action_dim):
            sequence = mechanism_sequence(
                action_dim,
                mechanism,
                int(cfg.mujoco.probe_horizon),
                float(cfg.mujoco.probe_amplitude),
            )
            nominal_actual = run(
                snapshot, sequence, nominal_gains
            ).observations
            changed_gains = nominal_gains.copy()
            changed_gains[mechanism] = float(
                cfg.mujoco.calibration_gain
            )
            changed_actual = run(
                snapshot, sequence, changed_gains
            ).observations
            if episode < decision_calibration_episodes:
                future_sequence = mechanism_sequence(
                    action_dim,
                    mechanism,
                    int(cfg.mujoco.future_horizon),
                    float(cfg.mujoco.future_amplitude),
                )
                future_target = run(
                    snapshot, future_sequence, nominal_gains
                ).observations
                future_changed = run(
                    snapshot, future_sequence, changed_gains
                ).observations
                compensated_sequence = future_sequence.copy()
                compensated_sequence[:, mechanism] /= float(
                    cfg.mujoco.calibration_gain
                )
                compensated_sequence = np.clip(
                    compensated_sequence,
                    low,
                    high,
                )
                nominal_compensated = run(
                    snapshot, compensated_sequence, nominal_gains
                ).observations
                changed_compensated = run(
                    snapshot, compensated_sequence, changed_gains
                ).observations
                false_positive_losses[mechanism].append(
                    min(
                        normalized_tracking_error(
                            nominal_compensated,
                            future_target,
                        ),
                        10.0,
                    )
                )
                false_negative_losses[mechanism].append(
                    max(
                        0.0,
                        min(
                            normalized_tracking_error(
                                future_changed,
                                future_target,
                            ),
                            10.0,
                        )
                        - min(
                            normalized_tracking_error(
                                changed_compensated,
                                future_target,
                            ),
                            10.0,
                        ),
                    )
                )
            predicted = predictor.predict(snapshot, observation, sequence)
            model_rollout_count += 1
            nominal_scores[mechanism].append(
                prediction_error(nominal_actual, predicted)
            )
            changed_scores[mechanism].append(
                prediction_error(changed_actual, predicted)
            )

    # Full cross-fault diagnostic channel. Every supported probe is executed
    # under nominal dynamics and under every supported dormant actuator fault.
    # Thus every active method uses exactly the same number of labelled
    # trajectories and transitions.
    episode_count = int(cfg.mujoco.calibration_episodes)
    fit_count = max(1, episode_count // 2)
    bin_count = int(cfg.mujoco.calibration_bins)
    smoothing = float(cfg.mujoco.calibration_smoothing)
    probe_scores = {
        probe: [[] for _ in range(action_dim + 1)]
        for probe in mechanisms
    }
    probe_coordinates = {
        probe: [[] for _ in range(action_dim + 1)]
        for probe in mechanisms
    }
    probe_return_losses = {probe: [] for probe in mechanisms}
    reference_actions = mechanism_sequence(
        action_dim,
        current,
        int(cfg.mujoco.probe_horizon),
        float(cfg.mujoco.passive_amplitude),
    )

    for episode in trange(
        episode_count,
        desc=f"calibrate:channel:{cfg.env.name}:{cfg.monitor.name}",
    ):
        observation, _ = env.reset(seed=seed + 640_001 + episode)
        snapshot = snapshot_env(env)
        reference_actual = run(
            snapshot,
            reference_actions,
            nominal_gains,
        )
        for probe in mechanisms:
            actions = mechanism_sequence(
                action_dim,
                probe,
                int(cfg.mujoco.probe_horizon),
                float(cfg.mujoco.probe_amplitude),
            )
            nominal_prediction = predictor.predict(
                snapshot,
                observation,
                actions,
            )
            model_rollout_count += 1
            target_prediction = None
            if use_matched_score:
                target_gains = nominal_gains.copy()
                target_gains[probe] = float(
                    cfg.mujoco.calibration_gain
                )
                target_prediction = predictor.predict_with_gains(
                    snapshot,
                    observation,
                    actions,
                    target_gains,
                )
                model_rollout_count += 1

            def score(actual: np.ndarray) -> float:
                if not use_matched_score:
                    return prediction_error(
                        actual,
                        nominal_prediction,
                    )
                assert target_prediction is not None
                return matched_signature_score(
                    actual,
                    nominal_prediction,
                    target_prediction,
                )

            def coordinate(actual: np.ndarray) -> float:
                if not use_matched_score:
                    return 0.0
                assert target_prediction is not None
                return matched_signature_coordinate(
                    actual,
                    nominal_prediction,
                    target_prediction,
                )

            nominal_actual = run(
                snapshot,
                actions,
                nominal_gains,
            )
            nominal_score = score(nominal_actual.observations)
            probe_scores[probe][0].append(nominal_score)
            probe_coordinates[probe][0].append(
                coordinate(nominal_actual.observations)
            )
            # The current-actuator fault is outside the benchmark support and
            # has zero prior mass. Keep its channel nominal without spending
            # fault-labelled interactions on an impossible hypothesis.
            probe_scores[probe][current + 1].append(nominal_score)
            probe_coordinates[probe][current + 1].append(
                coordinate(nominal_actual.observations)
            )
            probe_return_losses[probe].append(
                max(
                    0.0,
                    float(reference_actual.rewards.sum())
                    - float(nominal_actual.rewards.sum()),
                )
            )
            for mechanism in mechanisms:
                gains = nominal_gains.copy()
                gains[mechanism] = float(
                    cfg.mujoco.calibration_gain
                )
                actual = run(snapshot, actions, gains)
                probe_scores[probe][mechanism + 1].append(
                    score(actual.observations)
                )
                probe_coordinates[probe][mechanism + 1].append(
                    coordinate(actual.observations)
                )

    uniform = np.full(bin_count, 1.0 / bin_count, dtype=np.float64)
    bin_edges = np.zeros(
        (action_dim, bin_count - 1),
        dtype=np.float64,
    )
    nominal_distributions = np.tile(uniform, (action_dim, 1))
    changed_distributions = np.tile(uniform, (action_dim, 1))
    raw_aucs = np.full(action_dim, 0.5, dtype=np.float64)
    aucs = np.full(action_dim, 0.5, dtype=np.float64)
    effects = np.zeros(action_dim, dtype=np.float64)
    nominal_probe_return_losses = np.zeros(
        action_dim,
        dtype=np.float64,
    )
    coordinate_nominal_centers = np.zeros(action_dim, dtype=np.float64)
    coordinate_changed_centers = np.ones(action_dim, dtype=np.float64)
    coordinate_scales = np.ones(action_dim, dtype=np.float64)
    hypothesis_channels = []
    supported_hypotheses = [0, *[mechanism + 1 for mechanism in mechanisms]]

    for probe in mechanisms:
        pooled_fit = np.concatenate(
            [
                np.asarray(
                    probe_scores[probe][hypothesis][:fit_count],
                    dtype=np.float64,
                )
                for hypothesis in supported_hypotheses
            ]
        )
        quantiles = np.arange(1, bin_count, dtype=np.float64) / bin_count
        edges = np.quantile(pooled_fit, quantiles)
        bin_edges[probe] = edges
        channel = []
        for hypothesis in range(action_dim + 1):
            values = np.asarray(
                probe_scores[probe][hypothesis][fit_count:],
                dtype=np.float64,
            )
            if values.size == 0:
                values = np.asarray(
                    probe_scores[probe][hypothesis],
                    dtype=np.float64,
                )
            outcomes = np.searchsorted(edges, values, side="right")
            counts = np.bincount(
                outcomes,
                minlength=bin_count,
            ).astype(np.float64)
            channel.append(
                (counts + smoothing)
                / (len(outcomes) + smoothing * bin_count)
            )
        channel_array = np.asarray(channel, dtype=np.float64)
        hypothesis_channels.append(channel_array)
        nominal_distributions[probe] = channel_array[0]
        changed_distributions[probe] = channel_array[probe + 1]

        nominal = np.asarray(
            probe_scores[probe][0][fit_count:],
            dtype=np.float64,
        )
        target = np.asarray(
            probe_scores[probe][probe + 1][fit_count:],
            dtype=np.float64,
        )
        if nominal.size == 0:
            nominal = np.asarray(
                probe_scores[probe][0],
                dtype=np.float64,
            )
            target = np.asarray(
                probe_scores[probe][probe + 1],
                dtype=np.float64,
            )
        raw_auc = _binary_auc(nominal, target)
        pooled_variance = 0.5 * (
            float(np.var(nominal)) + float(np.var(target))
        )
        raw_aucs[probe] = raw_auc
        aucs[probe] = max(raw_auc, 1.0 - raw_auc)
        effects[probe] = (
            float(np.mean(target)) - float(np.mean(nominal))
        ) / np.sqrt(max(pooled_variance, 1.0e-12))
        nominal_probe_return_losses[probe] = float(
            np.mean(probe_return_losses[probe])
        )
        if use_matched_score:
            nominal_coordinates = np.asarray(
                probe_coordinates[probe][0],
                dtype=np.float64,
            )
            changed_coordinates = np.asarray(
                probe_coordinates[probe][probe + 1],
                dtype=np.float64,
            )
            nominal_center = float(np.median(nominal_coordinates))
            changed_center = float(np.median(changed_coordinates))
            separation = changed_center - nominal_center
            if abs(separation) <= 1.0e-8:
                separation = 1.0
            normalized_residuals = np.concatenate(
                (
                    (nominal_coordinates - nominal_center) / separation,
                    (changed_coordinates - changed_center) / separation,
                )
            )
            coordinate_nominal_centers[probe] = nominal_center
            coordinate_changed_centers[probe] = changed_center
            coordinate_scales[probe] = max(
                1.4826 * float(np.median(np.abs(normalized_residuals))),
                1.0e-3,
            )

    # The passive binary detector and the downstream mitigation loss are
    # calibrated once, identically for all methods.
    passive_thresholds = []
    passive_directions = []
    for mechanism in range(action_dim):
        threshold, higher_is_changed = _fit_binary_threshold(
            np.asarray(nominal_scores[mechanism], dtype=np.float64),
            np.asarray(changed_scores[mechanism], dtype=np.float64),
            float(cfg.mujoco.calibration_false_positive_rate),
        )
        passive_thresholds.append(threshold)
        passive_directions.append(higher_is_changed)

    false_positive_loss_array = np.asarray(
        [float(np.mean(values)) for values in false_positive_losses],
        dtype=np.float64,
    )
    false_negative_loss_array = np.asarray(
        [float(np.mean(values)) for values in false_negative_losses],
        dtype=np.float64,
    )
    decision_epsilon = float(cfg.mujoco.decision_loss_epsilon)
    decision_thresholds = (
        false_positive_loss_array + decision_epsilon
    ) / (
        false_positive_loss_array
        + false_negative_loss_array
        + 2.0 * decision_epsilon
    )
    expected_real_trajectories = (
        episode_count * action_dim * 2
        + decision_calibration_episodes * action_dim * 4
        + episode_count
        * (1 + len(mechanisms) * (1 + len(mechanisms)))
    )
    expected_real_transitions = (
        episode_count
        * action_dim
        * 2
        * int(cfg.mujoco.probe_horizon)
        + decision_calibration_episodes
        * action_dim
        * 4
        * int(cfg.mujoco.future_horizon)
        + episode_count
        * (1 + len(mechanisms) * (1 + len(mechanisms)))
        * int(cfg.mujoco.probe_horizon)
    )
    if real_trajectory_count != expected_real_trajectories:
        raise RuntimeError(
            "Calibration trajectory budget mismatch: "
            f"observed={real_trajectory_count}, "
            f"expected={expected_real_trajectories}."
        )
    if real_transition_count != expected_real_transitions:
        raise RuntimeError(
            "Calibration transition budget mismatch: "
            f"observed={real_transition_count}, "
            f"expected={expected_real_transitions}."
        )
    return ProbeCalibration(
        bin_edges=bin_edges,
        nominal_distributions=nominal_distributions,
        changed_distributions=changed_distributions,
        passive_thresholds=np.asarray(
            passive_thresholds,
            dtype=np.float64,
        ),
        passive_higher_is_changed=np.asarray(
            passive_directions,
            dtype=np.bool_,
        ),
        raw_aucs=raw_aucs,
        aucs=aucs,
        standardized_effects=effects,
        false_positive_losses=false_positive_loss_array,
        false_negative_losses=false_negative_loss_array,
        decision_thresholds=decision_thresholds,
        hypothesis_probabilities=np.asarray(
            hypothesis_channels,
            dtype=np.float64,
        ),
        nominal_probe_return_losses=nominal_probe_return_losses,
        coordinate_nominal_centers=coordinate_nominal_centers,
        coordinate_changed_centers=coordinate_changed_centers,
        coordinate_scales=coordinate_scales,
        real_trajectory_count=real_trajectory_count,
        real_transition_count=real_transition_count,
        model_rollout_count=model_rollout_count,
    )


def _validate_comparison_budget(cfg: DictConfig) -> str:
    name = str(cfg.monitor.name)
    expected_period = int(cfg.mujoco.comparison_probe_period)
    actual_period = int(cfg.monitor.period)
    if actual_period != expected_period:
        raise ValueError(
            f"{name} must use comparison probe period "
            f"{expected_period}, got {actual_period}."
        )
    return "equal_budget_active"


def _validate_stage2_config(cfg: DictConfig) -> None:
    if int(cfg.stage2.interaction_budget) < 0:
        raise ValueError("stage2.interaction_budget must be non-negative.")
    alpha = float(cfg.stage2.certificate_alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("stage2.certificate_alpha must be in (0, 1).")
    minimum_return = float(cfg.stage2.minimum_return)
    if not 0.0 <= minimum_return <= 1.0:
        raise ValueError("stage2.minimum_return must be in [0, 1].")
    gain_min = float(cfg.stage2.gain_min)
    gain_max = float(cfg.stage2.gain_max)
    if not 0.0 < gain_min < gain_max < 1.0:
        raise ValueError(
            "stage2 gain range must satisfy 0 < gain_min < gain_max < 1."
        )
    if int(cfg.stage2.gain_grid_size) < 2:
        raise ValueError("stage2.gain_grid_size must be at least 2.")
    for name in (
        "likelihood_relative_temperature",
        "likelihood_minimum_temperature",
    ):
        if float(cfg.stage2[name]) <= 0.0:
            raise ValueError(f"stage2.{name} must be positive.")
    for name in (
        "abstention_cost",
        "stage1_cost_weight",
        "stage2_cost_weight",
    ):
        if float(cfg.stage2[name]) < 0.0:
            raise ValueError(f"stage2.{name} must be non-negative.")


def _sample_schedule(
    cfg: DictConfig,
    problem,
    rng: np.random.Generator,
    changed_mechanism: int | None = None,
) -> tuple[int, int, int]:
    if changed_mechanism is None:
        has_change = rng.random() >= float(
            cfg.mujoco.no_change_probability
        )
        changed_mechanism = (
            int(
                rng.choice(
                    problem.num_mechanisms,
                    p=problem.change_probabilities,
                )
            )
            if has_change
            else -1
        )
    change_episode = int(
        rng.integers(
            int(cfg.mujoco.change_episode_min),
            int(cfg.mujoco.change_episode_max) + 1,
        )
    )
    reveal_episode = int(
        rng.integers(
            max(int(cfg.mujoco.reveal_episode_min), change_episode + 1),
            int(cfg.mujoco.reveal_episode_max) + 1,
        )
    )
    return changed_mechanism, change_episode, reveal_episode


def _stratified_changed_mechanisms(
    cfg: DictConfig,
    problem,
    trial_count: int,
    seed: int,
) -> np.ndarray:
    probabilities = np.concatenate(
        [
            [float(cfg.mujoco.no_change_probability)],
            (
                1.0 - float(cfg.mujoco.no_change_probability)
            )
            * problem.change_probabilities,
        ]
    )
    expected = trial_count * probabilities
    counts = np.floor(expected).astype(np.int64)
    remaining = trial_count - int(counts.sum())
    if remaining:
        order = np.argsort(-(expected - counts), kind="stable")
        counts[order[:remaining]] += 1
    hypotheses = np.concatenate(
        [
            np.full(counts[0], -1, dtype=np.int64),
            *[
                np.full(counts[mechanism + 1], mechanism, dtype=np.int64)
                for mechanism in range(problem.num_mechanisms)
            ],
        ]
    )
    rng = np.random.default_rng(seed + 3_000_001)
    rng.shuffle(hypotheses)
    return hypotheses


def _calibrate_alert_threshold(
    cfg: DictConfig,
    problem,
    seed: int,
) -> float:
    """Calibrate an anytime, any-mechanism alert under the no-change law."""
    maxima = []
    trial_count = int(cfg.mujoco.alert_calibration_trials)
    for trial in trange(
        trial_count,
        desc=f"calibrate:alert:{cfg.env.name}:{cfg.monitor.name}",
    ):
        trial_seed = seed * 2_000_003 + 1_000_000 + trial
        rng = np.random.default_rng(trial_seed)
        monitor = build_monitor(cfg.monitor, problem, trial_seed)
        phantom_change_episode = int(
            rng.integers(
                int(cfg.mujoco.change_episode_min),
                int(cfg.mujoco.change_episode_max) + 1,
            )
        )
        reveal_episode = int(
            rng.integers(
                max(
                    int(cfg.mujoco.reveal_episode_min),
                    phantom_change_episode + 1,
                ),
                int(cfg.mujoco.reveal_episode_max) + 1,
            )
        )
        maximum = 0.0
        for episode in range(reveal_episode):
            monitor.begin_episode(episode, 0)
            passive_probability = (
                problem.passive_positive_if_nominal
            )
            monitor.observe(
                ProbeObservation(
                    episode=episode,
                    mechanism=problem.current_mechanism,
                    outcome=int(rng.random() < passive_probability),
                    cost=0.0,
                    kind="passive",
                )
            )
            selected = monitor.select_probe(episode)
            if selected is not None:
                candidate = problem.probes[selected]
                probabilities = problem.probe_outcome_probabilities(
                    candidate,
                    true_hypothesis=0,
                )
                monitor.observe(
                    ProbeObservation(
                        episode=episode,
                        mechanism=candidate.mechanism,
                        outcome=int(
                            rng.choice(
                                candidate.outcome_count,
                                p=probabilities,
                            )
                        ),
                        cost=candidate.cost,
                        kind="probe",
                        probe_index=selected,
                    )
                )
            maximum = max(
                maximum,
                float(monitor.changed_probabilities().max()),
            )
        maxima.append(maximum)
    return float(
        np.quantile(
            np.asarray(maxima, dtype=np.float64),
            1.0 - float(cfg.mujoco.alert_false_alarm_rate),
            method="higher",
        )
    )


def _calibrate_reveal_thresholds(
    cfg: DictConfig,
    problem,
    false_positive_losses: np.ndarray,
    false_negative_losses: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Tune every monitor's reveal decision under the same loss and channel.

    Monitor scores have different scales. Fixed hand-picked thresholds would
    therefore compare tuning quality rather than diagnostic quality. We fit
    one threshold per mechanism on independent synthetic trajectories sampled
    from the held-out calibrated channel.
    """
    trial_count = int(cfg.mujoco.reveal_calibration_trials)
    hypotheses = _stratified_changed_mechanisms(
        cfg,
        problem,
        trial_count,
        seed + 4_000_001,
    )
    scores = np.zeros(
        (trial_count, problem.num_mechanisms),
        dtype=np.float64,
    )
    labels = np.zeros_like(scores, dtype=np.int64)
    for trial in trange(
        trial_count,
        desc=f"calibrate:reveal:{cfg.env.name}:{cfg.monitor.name}",
    ):
        changed_mechanism = hypotheses[trial]
        trial_seed = seed * 2_000_003 + 2_000_000 + trial
        rng = np.random.default_rng(trial_seed)
        changed_mechanism, change_episode, reveal_episode = _sample_schedule(
            cfg,
            problem,
            rng,
            changed_mechanism=int(changed_mechanism),
        )
        monitor = build_monitor(cfg.monitor, problem, trial_seed)
        for episode in range(reveal_episode):
            active = (
                changed_mechanism >= 0
                and episode >= change_episode
            )
            true_hypothesis = (
                changed_mechanism + 1 if active else 0
            )
            monitor.begin_episode(episode, true_hypothesis)
            monitor.observe(
                problem.sample_passive_observation(
                    episode,
                    true_hypothesis,
                    rng,
                )
            )
            selected = monitor.select_probe(episode)
            if selected is not None:
                candidate = problem.probes[selected]
                monitor.observe(
                    problem.sample_probe_observation(
                        episode,
                        candidate,
                        true_hypothesis,
                        rng,
                    )
                )
        scores[trial] = monitor.changed_probabilities()
        if changed_mechanism >= 0:
            labels[trial, changed_mechanism] = 1

    thresholds = np.zeros(problem.num_mechanisms, dtype=np.float64)
    for mechanism in range(problem.num_mechanisms):
        values = np.unique(scores[:, mechanism])
        if len(values) > 1:
            midpoints = 0.5 * (values[:-1] + values[1:])
        else:
            midpoints = np.empty(0, dtype=np.float64)
        candidates = np.concatenate(
            (
                [float(values[0]) - 1.0e-12],
                midpoints,
                [float(values[-1]) + 1.0e-12],
            )
        )
        truth = labels[:, mechanism]
        fp_loss = max(
            float(false_positive_losses[mechanism]),
            float(cfg.mujoco.decision_loss_epsilon),
        )
        fn_loss = max(
            float(false_negative_losses[mechanism]),
            float(cfg.mujoco.decision_loss_epsilon),
        )
        risks = []
        for threshold in candidates:
            predicted = scores[:, mechanism] > threshold
            risks.append(
                fp_loss * float(np.mean(predicted & (truth == 0)))
                + fn_loss * float(np.mean((~predicted) & (truth == 1)))
            )
        minimum = min(risks)
        # Conservative tie break: among empirically equivalent thresholds,
        # choose the largest one to avoid unnecessary mitigation.
        best = [
            candidate
            for candidate, risk in zip(candidates, risks)
            if np.isclose(risk, minimum, rtol=0.0, atol=1.0e-12)
        ]
        thresholds[mechanism] = max(best)
    return thresholds


def _reveal_decisions(
    monitor,
    thresholds: np.ndarray,
) -> np.ndarray:
    return (
        monitor.changed_probabilities() > thresholds
    ).astype(np.int64)


def _run_stage2_recovery(
    cfg: DictConfig,
    env,
    predictor,
    monitor,
    problem,
    recovery_state: RecoveryState,
    action_dim: int,
    changed_mechanism: int,
    reveal_episode: int,
    seed: int,
) -> Stage2Recovery:
    """Recover local post-change dynamics before the future task is known."""
    budget = int(cfg.stage2.interaction_budget)
    if budget <= 0:
        return Stage2Recovery()
    del reveal_episode
    gains = np.ones(action_dim, dtype=np.float32)
    if changed_mechanism >= 0:
        gains[changed_mechanism] = float(cfg.mujoco.changed_gain)
    reference_actions = mechanism_sequence(
        action_dim,
        problem.current_mechanism,
        int(cfg.mujoco.probe_horizon),
        float(cfg.mujoco.passive_amplitude),
    )
    probe_count = 0
    probe_cost = 0.0
    probe_steps = 0
    probe_return_loss = 0.0
    model_rollouts = 0

    for step in range(budget):
        gain_mean, gain_second = recovery_state.gain_moments()
        gain_variance = recovery_state.gain_variances()
        control_risk = np.maximum(
            0.0,
            1.0 - np.square(gain_mean) / np.maximum(gain_second, 1.0e-8),
        )
        probe_mechanisms = np.asarray(
            [candidate.mechanism for candidate in problem.probes],
            dtype=np.int64,
        )
        probe_costs = np.asarray(
            [candidate.cost for candidate in problem.probes],
            dtype=np.float64,
        )
        context = RecoverySelectionContext(
            information_value=gain_variance[probe_mechanisms],
            task_information_value=(
                gain_variance[probe_mechanisms]
                * problem.task_probabilities[probe_mechanisms]
            ),
            control_risk=(
                control_risk[probe_mechanisms]
                * problem.future_weights[probe_mechanisms]
            ),
            costs=probe_costs,
        )
        selected = monitor.select_recovery_probe(context, step)
        if selected is None:
            continue
        if not 0 <= selected < len(problem.probes):
            raise ValueError(
                f"Recovery probe index {selected} is outside the probe set."
            )
        candidate = problem.probes[selected]
        observation, _ = env.reset(seed=seed + 850_001 + step)
        snapshot = snapshot_env(env)
        actions = mechanism_sequence(
            action_dim,
            candidate.mechanism,
            int(cfg.mujoco.probe_horizon),
            float(cfg.mujoco.probe_amplitude),
        )
        reference = execute_trajectory(
            env,
            snapshot,
            reference_actions,
            gains,
        )
        actual = execute_trajectory(
            env,
            snapshot,
            actions,
            gains,
        )
        nominal_prediction = predictor.predict_with_gains(
            snapshot,
            observation,
            actions,
            np.ones(action_dim, dtype=np.float32),
        )
        model_rollouts += 1
        nominal_error = prediction_error(
            actual.observations,
            nominal_prediction,
        )
        fault_errors = []
        for candidate_gain in recovery_state.fault_gain_support:
            candidate_gains = np.ones(action_dim, dtype=np.float32)
            candidate_gains[candidate.mechanism] = float(candidate_gain)
            candidate_prediction = predictor.predict_with_gains(
                snapshot,
                observation,
                actions,
                candidate_gains,
            )
            model_rollouts += 1
            fault_errors.append(
                prediction_error(
                    actual.observations,
                    candidate_prediction,
                )
            )
        recovery_state.update(
            candidate.mechanism,
            nominal_error,
            np.asarray(fault_errors, dtype=np.float64),
            float(cfg.stage2.likelihood_relative_temperature),
            float(cfg.stage2.likelihood_minimum_temperature),
        )
        probe_count += 1
        probe_cost += candidate.cost
        probe_steps += candidate.length
        probe_return_loss += max(
            0.0,
            float(reference.rewards.sum()) - float(actual.rewards.sum()),
        )

    return Stage2Recovery(
        probe_count=probe_count,
        probe_cost=float(probe_cost),
        probe_steps=probe_steps,
        probe_return_loss=float(probe_return_loss),
        model_rollouts=model_rollouts,
    )


def _future_task_evaluation(
    cfg: DictConfig,
    env,
    problem,
    plan: Stage2Plan,
    changed_mechanism: int,
    seed: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    action_dim = problem.num_mechanisms
    nominal_gains = np.ones(action_dim, dtype=np.float32)
    true_gains = nominal_gains.copy()
    if changed_mechanism >= 0:
        true_gains[changed_mechanism] = float(cfg.mujoco.changed_gain)
    low, high = action_bounds(env)
    weighted_regret = 0.0
    selective_weighted_regret = 0.0
    weighted_return = 0.0
    selective_weighted_return = 0.0
    oracle_weighted_return = 0.0
    readiness_coverage = 0.0
    accepted_task_mass = 0.0
    selective_failure_mass = 0.0
    certificate_violation_mass = 0.0
    certificate_lcb_mean = 0.0
    changed_error = float("nan")
    changed_deployed_error = float("nan")
    changed_ready = float("nan")
    changed_lcb = float("nan")
    changed_certificate_violation = float("nan")
    task_rows: list[dict[str, Any]] = []

    for mechanism in range(action_dim):
        if mechanism == problem.current_mechanism:
            continue
        observation, _ = env.reset(seed=seed + 900_001 + mechanism)
        del observation
        snapshot = snapshot_env(env)
        nominal_actions = mechanism_sequence(
            action_dim,
            mechanism,
            int(cfg.mujoco.future_horizon),
            float(cfg.mujoco.future_amplitude),
        )
        target = execute_trajectory(
            env,
            snapshot,
            nominal_actions,
            nominal_gains,
        ).observations

        chosen_actions = adapt_task_actions(
            nominal_actions,
            mechanism,
            float(plan.gain_corrections[mechanism]),
            low,
            high,
        )
        achieved = execute_trajectory(
            env,
            snapshot,
            chosen_actions,
            true_gains,
        ).observations

        fallback = execute_trajectory(
            env,
            snapshot,
            nominal_actions,
            true_gains,
        ).observations
        task_ready = bool(plan.ready[mechanism])
        deployed = achieved if task_ready else fallback

        oracle_actions = nominal_actions.copy()
        if mechanism == changed_mechanism:
            oracle_actions[:, mechanism] /= float(cfg.mujoco.changed_gain)
        oracle_actions = np.clip(oracle_actions, low, high)
        oracle = execute_trajectory(
            env,
            snapshot,
            oracle_actions,
            true_gains,
        ).observations

        error = min(normalized_tracking_error(achieved, target), 10.0)
        deployed_error = min(
            normalized_tracking_error(deployed, target),
            10.0,
        )
        oracle_error = min(normalized_tracking_error(oracle, target), 10.0)
        task_return = float(np.exp(-error))
        deployed_return = float(np.exp(-deployed_error))
        oracle_return = float(np.exp(-oracle_error))
        task_weight = float(problem.task_probabilities[mechanism])
        regret_weight = float(problem.future_weights[mechanism])
        weighted_regret += regret_weight * max(0.0, error - oracle_error)
        selective_weighted_regret += regret_weight * max(
            0.0,
            deployed_error - oracle_error,
        )
        weighted_return += task_weight * task_return
        selective_weighted_return += task_weight * deployed_return
        oracle_weighted_return += task_weight * np.exp(-oracle_error)
        readiness_coverage += task_weight * float(task_ready)
        certificate_lcb_mean += (
            task_weight * float(plan.predicted_return_lcb[mechanism])
        )
        if task_ready:
            accepted_task_mass += task_weight
            selective_failure_mass += task_weight * float(
                task_return < float(cfg.stage2.minimum_return)
            )
            certificate_violation_mass += task_weight * float(
                task_return + 1.0e-12
                < float(plan.predicted_return_lcb[mechanism])
            )
        if mechanism == changed_mechanism:
            changed_error = error
            changed_deployed_error = deployed_error
            changed_ready = float(task_ready)
            changed_lcb = float(plan.predicted_return_lcb[mechanism])
            changed_certificate_violation = float(
                task_ready
                and task_return + 1.0e-12
                < float(plan.predicted_return_lcb[mechanism])
            )
        task_rows.append(
            {
                "task_mechanism": mechanism,
                "task_probability": task_weight,
                "fault_probability": float(
                    plan.fault_probabilities[mechanism]
                ),
                "estimated_gain": float(
                    plan.estimated_gains[mechanism]
                ),
                "gain_standard_deviation": float(
                    plan.gain_standard_deviations[mechanism]
                ),
                "gain_correction": float(
                    plan.gain_corrections[mechanism]
                ),
                "predicted_return_mean": float(
                    plan.predicted_return_mean[mechanism]
                ),
                "certificate_lcb": float(
                    plan.predicted_return_lcb[mechanism]
                ),
                "ready": int(task_ready),
                "actual_policy_return": task_return,
                "actual_deployed_return": deployed_return,
                "oracle_return": oracle_return,
                "policy_regret": max(0.0, error - oracle_error),
                "deployed_regret": max(
                    0.0,
                    deployed_error - oracle_error,
                ),
                "selective_failure": int(
                    task_ready
                    and task_return < float(cfg.stage2.minimum_return)
                ),
                "certificate_violation": int(
                    task_ready
                    and task_return + 1.0e-12
                    < float(plan.predicted_return_lcb[mechanism])
                ),
            }
        )

    metrics = {
        "future_regret": float(weighted_regret),
        "selective_future_regret": float(selective_weighted_regret),
        "future_return": float(weighted_return),
        "selective_future_return": float(selective_weighted_return),
        "oracle_future_return": float(oracle_weighted_return),
        "stage2_readiness_coverage": float(readiness_coverage),
        "stage2_abstention_mass": float(max(0.0, 1.0 - readiness_coverage)),
        "stage2_accepted_task_mass": float(accepted_task_mass),
        "stage2_selective_failure_mass": float(selective_failure_mass),
        "stage2_certificate_violation_mass": float(
            certificate_violation_mass
        ),
        "stage2_certificate_lcb": float(certificate_lcb_mean),
        "changed_task_error": changed_error,
        "changed_task_return": (
            float(np.exp(-changed_error))
            if changed_mechanism >= 0
            else float("nan")
        ),
        "changed_task_success": (
            float(
                changed_error
                <= float(cfg.mujoco.future_success_threshold)
            )
            if changed_mechanism >= 0
            else float("nan")
        ),
        "changed_task_deployed_error": changed_deployed_error,
        "changed_task_deployed_return": (
            float(np.exp(-changed_deployed_error))
            if changed_mechanism >= 0
            else float("nan")
        ),
        "changed_task_ready": changed_ready,
        "changed_task_abstained": (
            1.0 - changed_ready
            if changed_mechanism >= 0
            else float("nan")
        ),
        "changed_task_certificate_lcb": changed_lcb,
        "changed_task_certificate_violation": (
            changed_certificate_violation
        ),
    }
    return metrics, task_rows


def evaluate_mujoco_readiness(cfg: DictConfig) -> dict[str, Any]:
    seed_everything(int(cfg.seed))
    _validate_stage2_config(cfg)
    comparison_group = _validate_comparison_budget(cfg)
    env = make_env(cfg.env)
    predictor = build_predictor(cfg)
    low, _ = action_bounds(env)
    action_dim = int(low.size)
    calibration = _calibrate_probe_channel(
        cfg,
        env,
        predictor,
        action_dim,
        int(cfg.seed),
    )
    problem = build_monitor_problem(
        cfg,
        action_dim,
        calibration.nominal_distributions,
        calibration.changed_distributions,
        calibration.decision_thresholds,
        probe_hypothesis_probabilities=(
            calibration.hypothesis_probabilities
        ),
        gain_coordinate_scales=calibration.coordinate_scales,
    )
    alert_threshold = _calibrate_alert_threshold(
        cfg,
        problem,
        int(cfg.seed),
    )
    reveal_thresholds = _calibrate_reveal_thresholds(
        cfg,
        problem,
        calibration.false_positive_losses,
        calibration.false_negative_losses,
        int(cfg.seed),
    )
    output_directory = Path(cfg.paths.experiment_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = output_directory / "summary.json"
    trials_path = output_directory / "trials.csv"
    trajectories_path = output_directory / "trajectories.csv"
    stage2_path = output_directory / "stage2.csv"
    for stale_path in (
        summary_path,
        trials_path,
        trajectories_path,
        stage2_path,
    ):
        stale_path.unlink(missing_ok=True)
    trial_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    stage2_rows: list[dict[str, Any]] = []
    trial_mechanisms = _stratified_changed_mechanisms(
        cfg,
        problem,
        int(cfg.mujoco.trials),
        int(cfg.seed),
    )

    for trial in trange(
        int(cfg.mujoco.trials),
        desc=f"mujoco:{cfg.env.name}:{cfg.monitor.name}",
    ):
        trial_seed = int(cfg.seed) * 1_000_003 + trial
        rng = np.random.default_rng(trial_seed)
        changed_mechanism, change_episode, reveal_episode = _sample_schedule(
            cfg,
            problem,
            rng,
            changed_mechanism=int(trial_mechanisms[trial]),
        )
        monitor = build_monitor(cfg.monitor, problem, trial_seed)
        total_probe_cost = 0.0
        total_probe_steps = 0
        total_probe_return_loss = 0.0
        probe_count = 0
        online_model_rollouts = 0
        first_detection: int | None = None
        first_alert: int | None = None
        prechange_false_alarm = False
        any_false_alarm = False
        invariance_errors: list[float] = []
        passive_scores: list[float] = []
        probe_scores: list[float] = []

        for episode in range(reveal_episode):
            change_active = (
                changed_mechanism >= 0 and episode >= change_episode
            )
            true_hypothesis = (
                changed_mechanism + 1 if change_active else 0
            )
            gains = np.ones(action_dim, dtype=np.float32)
            if change_active:
                gains[changed_mechanism] = float(cfg.mujoco.changed_gain)
            monitor.begin_episode(episode, true_hypothesis)

            observation, _ = env.reset(
                seed=trial_seed + 10_000 * episode
            )
            snapshot = snapshot_env(env)
            passive_actions = mechanism_sequence(
                action_dim,
                problem.current_mechanism,
                int(cfg.mujoco.passive_horizon),
                float(cfg.mujoco.passive_amplitude),
            )
            passive_actual = execute_trajectory(
                env,
                snapshot,
                passive_actions,
                gains,
            )
            passive_nominal = execute_trajectory(
                env,
                snapshot,
                passive_actions,
                np.ones(action_dim, dtype=np.float32),
            )
            invariance_errors.append(
                prediction_error(
                    passive_actual.observations,
                    passive_nominal.observations,
                )
            )
            passive_predicted = predictor.predict(
                snapshot,
                observation,
                passive_actions,
            )
            online_model_rollouts += 1
            passive_score = prediction_error(
                passive_actual.observations,
                passive_predicted,
            )
            passive_scores.append(passive_score)
            monitor.observe(
                ProbeObservation(
                    episode=episode,
                    mechanism=problem.current_mechanism,
                    outcome=int(
                        _is_positive(
                            passive_score,
                            calibration.passive_thresholds[
                                problem.current_mechanism
                            ],
                            bool(
                                calibration.passive_higher_is_changed[
                                    problem.current_mechanism
                                ]
                            ),
                        )
                    ),
                    cost=0.0,
                    kind="passive",
                )
            )

            selected = monitor.select_probe(episode)
            selected_mechanism = -1
            selected_score = float("nan")
            selected_coordinate: float | None = None
            if selected is not None:
                candidate = problem.probes[selected]
                selected_mechanism = candidate.mechanism
                probe_actions = mechanism_sequence(
                    action_dim,
                    candidate.mechanism,
                    int(cfg.mujoco.probe_horizon),
                    float(cfg.mujoco.probe_amplitude),
                )
                probe_actual = execute_trajectory(
                    env,
                    snapshot,
                    probe_actions,
                    gains,
                )
                probe_predicted = predictor.predict(
                    snapshot,
                    observation,
                    probe_actions,
                )
                online_model_rollouts += 1
                use_matched_score = (
                    str(cfg.monitor.get("score", ""))
                    == "matched_signature"
                )
                if use_matched_score:
                    target_gains = np.ones(action_dim, dtype=np.float32)
                    target_gains[candidate.mechanism] = float(
                        cfg.mujoco.calibration_gain
                    )
                    target_predicted = predictor.predict_with_gains(
                        snapshot,
                        observation,
                        probe_actions,
                        target_gains,
                    )
                    online_model_rollouts += 1
                    selected_score = matched_signature_score(
                        probe_actual.observations,
                        probe_predicted,
                        target_predicted,
                    )
                    raw_coordinate = matched_signature_coordinate(
                        probe_actual.observations,
                        probe_predicted,
                        target_predicted,
                    )
                    nominal_center = float(
                        calibration.coordinate_nominal_centers[
                            candidate.mechanism
                        ]
                    )
                    changed_center = float(
                        calibration.coordinate_changed_centers[
                            candidate.mechanism
                        ]
                    )
                    separation = changed_center - nominal_center
                    if abs(separation) <= 1.0e-8:
                        separation = 1.0
                    selected_coordinate = (
                        raw_coordinate - nominal_center
                    ) / separation
                else:
                    selected_score = prediction_error(
                        probe_actual.observations,
                        probe_predicted,
                    )
                probe_scores.append(selected_score)
                monitor.observe(
                    ProbeObservation(
                        episode=episode,
                        mechanism=candidate.mechanism,
                        outcome=_score_bin(
                            selected_score,
                            calibration.bin_edges[candidate.mechanism],
                        ),
                        cost=candidate.cost,
                        kind="probe",
                        probe_index=selected,
                        continuous_value=selected_coordinate,
                    )
                )
                total_probe_cost += candidate.cost
                total_probe_steps += candidate.length
                total_probe_return_loss += max(
                    0.0,
                    float(passive_actual.rewards.sum())
                    - float(probe_actual.rewards.sum()),
                )
                probe_count += 1

            alert_probabilities = monitor.changed_probabilities()
            any_alarm = bool(
                np.any(alert_probabilities > alert_threshold)
            )
            if any_alarm and first_alert is None:
                first_alert = episode
            if episode < change_episode and any_alarm:
                prechange_false_alarm = True
            if changed_mechanism < 0 and any_alarm:
                any_false_alarm = True
            if (
                change_active
                and first_detection is None
                and alert_probabilities[changed_mechanism]
                > alert_threshold
            ):
                first_detection = episode
            decisions = _reveal_decisions(
                monitor,
                reveal_thresholds,
            )
            if bool(cfg.mujoco.save_trajectories):
                trajectory_rows.append(
                    {
                        "trial": trial,
                        "episode": episode,
                        "monitor": str(cfg.monitor.name),
                        "changed_mechanism": changed_mechanism,
                        "change_episode": change_episode,
                        "reveal_episode": reveal_episode,
                        "probe_mechanism": selected_mechanism,
                        "probe_outcome": (
                            _score_bin(
                                selected_score,
                                calibration.bin_edges[selected_mechanism],
                            )
                            if selected_mechanism >= 0
                            else -1
                        ),
                        "passive_residual": passive_score,
                        "probe_residual": selected_score,
                        "cumulative_probe_cost": total_probe_cost,
                        "detected": int(
                            changed_mechanism >= 0
                            and decisions[changed_mechanism] == 1
                        ),
                    }
                )

        decisions = _reveal_decisions(
            monitor,
            reveal_thresholds,
        )
        stage2_belief_before = monitor.hypothesis_probabilities()
        gain_support = RecoveryState.gain_support(
            float(cfg.stage2.gain_min),
            float(cfg.stage2.gain_max),
            int(cfg.stage2.gain_grid_size),
            float(cfg.mujoco.calibration_gain),
        )
        stage1_gain_prior = monitor.stage2_gain_prior(gain_support)
        recovery_state = RecoveryState.from_stage1(
            stage2_belief_before,
            action_dim,
            problem.current_mechanism,
            float(cfg.stage2.gain_min),
            float(cfg.stage2.gain_max),
            int(cfg.stage2.gain_grid_size),
            float(cfg.mujoco.calibration_gain),
            conditional_gain_probabilities=stage1_gain_prior,
        )
        recovery_entropy_before = recovery_entropy(recovery_state)
        gain_mean_before, _ = recovery_state.gain_moments()
        stage2_triggered = bool(
            cfg.stage2.enabled
            and (
                not bool(cfg.stage2.require_alert)
                or first_alert is not None
            )
        )
        recovery = (
            _run_stage2_recovery(
                cfg,
                env,
                predictor,
                monitor,
                problem,
                recovery_state,
                action_dim,
                changed_mechanism,
                reveal_episode,
                trial_seed,
            )
            if stage2_triggered
            else Stage2Recovery()
        )
        stage2_belief_after = (
            recovery_state.hypothesis_probabilities.copy()
        )
        recovery_entropy_after = recovery_entropy(recovery_state)
        plan = build_stage2_plan(
            cfg,
            env,
            predictor,
            problem,
            recovery_state,
            trial_seed,
        )
        online_model_rollouts += (
            recovery.model_rollouts + plan.model_rollouts
        )
        future, trial_stage2_rows = _future_task_evaluation(
            cfg,
            env,
            problem,
            plan,
            changed_mechanism,
            trial_seed,
        )
        stage2_rows.extend(
            {
                "trial": trial,
                "monitor": str(cfg.monitor.name),
                "changed_mechanism": changed_mechanism,
                "stage2_triggered": int(stage2_triggered),
                **task_row,
            }
            for task_row in trial_stage2_rows
        )
        detection_delay = (
            float(first_detection - change_episode)
            if first_detection is not None
            else (
                float(reveal_episode - change_episode)
                if changed_mechanism >= 0
                else float("nan")
            )
        )
        row = {
            "trial": trial,
            "monitor": str(cfg.monitor.name),
            "seed": int(cfg.seed),
            "has_change": int(changed_mechanism >= 0),
            "changed_mechanism": changed_mechanism,
            "change_episode": change_episode,
            "reveal_episode": reveal_episode,
            "probe_count": probe_count,
            "probe_cost": total_probe_cost,
            "probe_steps": total_probe_steps,
            "online_model_rollouts": online_model_rollouts,
            "probe_return_loss": total_probe_return_loss,
            "stage1_probe_count": probe_count,
            "stage1_probe_cost": total_probe_cost,
            "stage1_probe_steps": total_probe_steps,
            "stage1_probe_return_loss": total_probe_return_loss,
            "stage1_alerted": int(first_alert is not None),
            "detection_delay": detection_delay,
            "detected_before_reveal": (
                int(first_detection is not None)
                if changed_mechanism >= 0
                else float("nan")
            ),
            "prechange_false_alarm": (
                int(prechange_false_alarm)
                if changed_mechanism >= 0
                else float("nan")
            ),
            "no_change_false_alarm": (
                int(any_false_alarm)
                if changed_mechanism < 0
                else float("nan")
            ),
            "no_change_reveal_mitigation": (
                int(np.any(decisions))
                if changed_mechanism < 0
                else float("nan")
            ),
            "changed_reveal_mitigation": (
                int(decisions[changed_mechanism] == 1)
                if changed_mechanism >= 0
                else float("nan")
            ),
            "stage2_triggered": int(stage2_triggered),
            "stage2_probe_count": recovery.probe_count,
            "stage2_probe_cost": recovery.probe_cost,
            "stage2_probe_steps": recovery.probe_steps,
            "stage2_probe_return_loss": recovery.probe_return_loss,
            "stage2_model_rollouts": (
                recovery.model_rollouts + plan.model_rollouts
            ),
            "stage2_belief_entropy_before": belief_entropy(
                stage2_belief_before
            ),
            "stage2_belief_entropy_after": belief_entropy(
                stage2_belief_after
            ),
            "stage2_recovery_entropy_before": recovery_entropy_before,
            "stage2_recovery_entropy_after": recovery_entropy_after,
            "stage2_changed_gain_estimate_before": (
                float(gain_mean_before[changed_mechanism])
                if changed_mechanism >= 0
                else float("nan")
            ),
            "stage2_changed_gain_estimate_after": (
                float(plan.estimated_gains[changed_mechanism])
                if changed_mechanism >= 0
                else float("nan")
            ),
            "stage2_changed_gain_error_before": (
                abs(
                    float(gain_mean_before[changed_mechanism])
                    - float(cfg.mujoco.changed_gain)
                )
                if changed_mechanism >= 0
                else float("nan")
            ),
            "stage2_changed_gain_error_after": (
                abs(
                    float(plan.estimated_gains[changed_mechanism])
                    - float(cfg.mujoco.changed_gain)
                )
                if changed_mechanism >= 0
                else float("nan")
            ),
            "stage2_changed_gain_std_after": (
                float(plan.gain_standard_deviations[changed_mechanism])
                if changed_mechanism >= 0
                else float("nan")
            ),
            "current_invariance_mse": float(np.mean(invariance_errors)),
            "passive_residual": float(np.mean(passive_scores)),
            "probe_residual": (
                float(np.mean(probe_scores))
                if probe_scores
                else float("nan")
            ),
            **future,
        }
        row["overall_interaction_cost"] = float(
            total_probe_cost + recovery.probe_cost
        )
        row["overall_regret"] = float(
            future["selective_future_regret"]
            + float(cfg.stage2.stage1_cost_weight) * total_probe_cost
            + float(cfg.stage2.stage2_cost_weight) * recovery.probe_cost
            + float(cfg.stage2.abstention_cost)
            * future["stage2_abstention_mass"]
        )
        row.update(
            {
                f"monitor_{key}": json_scalar(value)
                for key, value in monitor.diagnostics().items()
            }
        )
        trial_rows.append(row)

    predictor.close()
    env.close()
    metric_keys = (
        "probe_count",
        "probe_cost",
        "probe_steps",
        "online_model_rollouts",
        "probe_return_loss",
        "stage1_probe_count",
        "stage1_probe_cost",
        "stage1_probe_steps",
        "stage1_probe_return_loss",
        "stage1_alerted",
        "detection_delay",
        "detected_before_reveal",
        "prechange_false_alarm",
        "no_change_false_alarm",
        "no_change_reveal_mitigation",
        "changed_reveal_mitigation",
        "current_invariance_mse",
        "passive_residual",
        "probe_residual",
        "stage2_triggered",
        "stage2_probe_count",
        "stage2_probe_cost",
        "stage2_probe_steps",
        "stage2_probe_return_loss",
        "stage2_model_rollouts",
        "stage2_belief_entropy_before",
        "stage2_belief_entropy_after",
        "stage2_recovery_entropy_before",
        "stage2_recovery_entropy_after",
        "stage2_changed_gain_estimate_before",
        "stage2_changed_gain_estimate_after",
        "stage2_changed_gain_error_before",
        "stage2_changed_gain_error_after",
        "stage2_changed_gain_std_after",
        "stage2_readiness_coverage",
        "stage2_abstention_mass",
        "stage2_accepted_task_mass",
        "stage2_selective_failure_mass",
        "stage2_certificate_violation_mass",
        "stage2_certificate_lcb",
        "future_regret",
        "selective_future_regret",
        "future_return",
        "selective_future_return",
        "oracle_future_return",
        "changed_task_error",
        "changed_task_return",
        "changed_task_success",
        "changed_task_deployed_error",
        "changed_task_deployed_return",
        "changed_task_ready",
        "changed_task_abstained",
        "changed_task_certificate_lcb",
        "changed_task_certificate_violation",
        "overall_interaction_cost",
        "overall_regret",
    )
    aggregate = defaultdict(float)
    for key in metric_keys:
        aggregate[f"{key}_mean"] = _finite_mean(trial_rows, key)
    accepted_mass = float(
        np.sum(
            [
                float(row["stage2_accepted_task_mass"])
                for row in trial_rows
            ]
        )
    )
    aggregate["stage2_selective_risk"] = (
        float(
            np.sum(
                [
                    float(row["stage2_selective_failure_mass"])
                    for row in trial_rows
                ]
            )
        )
        / accepted_mass
        if accepted_mass > 0.0
        else float("nan")
    )
    aggregate["stage2_certificate_violation_rate"] = (
        float(
            np.sum(
                [
                    float(row["stage2_certificate_violation_mass"])
                    for row in trial_rows
                ]
            )
        )
        / accepted_mass
        if accepted_mass > 0.0
        else float("nan")
    )
    if str(cfg.monitor.name) == "ours":
        aggregate["monitor_severity_updates_mean"] = _finite_mean(
            trial_rows,
            "monitor_severity_updates",
        )
        aggregate["monitor_severity_entropy_mean"] = _finite_mean(
            trial_rows,
            "monitor_severity_entropy",
        )
    summary = {
        "protocol_version": 3,
        "monitor": str(cfg.monitor.name),
        "baseline_family": str(cfg.monitor.family),
        "environment": str(cfg.env.name),
        "problem": str(cfg.mujoco.name),
        "model_source": str(cfg.mujoco.model_source),
        "calibration_gain": float(cfg.mujoco.calibration_gain),
        "true_changed_gain": float(cfg.mujoco.changed_gain),
        "decision_rule": "shared_calibrated_mitigation_loss",
        "stage2_recovery_rule": (
            "stage1_conditioned_local_gain_identification"
        ),
        "stage2_policy_rule": "recovered_gain_bayes_adapter",
        "stage2_certificate_rule": "posterior_cantelli_return_lcb",
        "alert_rule": "calibrated_anytime_familywise",
        "alert_threshold": alert_threshold,
        "alert_target_false_alarm_rate": float(
            cfg.mujoco.alert_false_alarm_rate
        ),
        "seed": int(cfg.seed),
        "trials": len(trial_rows),
        "no_change_trials": int(
            np.sum(trial_mechanisms < 0)
        ),
        "changed_trials": int(
            np.sum(trial_mechanisms >= 0)
        ),
        "changed_trials_per_mechanism": [
            int(np.sum(trial_mechanisms == mechanism))
            for mechanism in range(action_dim)
        ],
        "passive_residual_thresholds": (
            calibration.passive_thresholds.tolist()
        ),
        "probe_bin_edges": calibration.bin_edges.tolist(),
        "probe_nominal_distributions": (
            calibration.nominal_distributions.tolist()
        ),
        "probe_changed_distributions": (
            calibration.changed_distributions.tolist()
        ),
        "probe_raw_auc": calibration.raw_aucs.tolist(),
        "probe_separability_auc": calibration.aucs.tolist(),
        "probe_standardized_effect": (
            calibration.standardized_effects.tolist()
        ),
        "matched_coordinate_nominal_centers": (
            calibration.coordinate_nominal_centers.tolist()
        ),
        "matched_coordinate_changed_centers": (
            calibration.coordinate_changed_centers.tolist()
        ),
        "matched_coordinate_scales": (
            calibration.coordinate_scales.tolist()
        ),
        "false_positive_mitigation_loss": (
            calibration.false_positive_losses.tolist()
        ),
        "false_negative_mitigation_loss": (
            calibration.false_negative_losses.tolist()
        ),
        "bayes_decision_thresholds": (
            calibration.decision_thresholds.tolist()
        ),
        "reveal_decision_thresholds": reveal_thresholds.tolist(),
        "probe_separability_auc_mean": float(
            np.mean(
                np.delete(
                    calibration.aucs,
                    problem.current_mechanism,
                )
            )
        ),
        "comparison_protocol": {
            "comparison_group": comparison_group,
            "probe_channel": "held_out_full_cross_fault",
            "probe_score": (
                "matched_signature"
                if str(cfg.monitor.get("score", ""))
                == "matched_signature"
                else "prediction_mse"
            ),
            "fault_label_access": "same_for_all_methods",
            "calibration_real_trajectories": (
                calibration.real_trajectory_count
            ),
            "calibration_real_transitions": (
                calibration.real_transition_count
            ),
            "calibration_model_rollouts": (
                calibration.model_rollout_count
            ),
            "probe_horizon": int(cfg.mujoco.probe_horizon),
            "probe_period": int(cfg.monitor.get("period", 0)),
            "alert_false_alarm_rate": float(
                cfg.mujoco.alert_false_alarm_rate
            ),
            "stage2_interaction_budget": int(
                cfg.stage2.interaction_budget
            ),
            "stage2_gain_grid_size": int(cfg.stage2.gain_grid_size),
            "stage2_gain_range": [
                float(cfg.stage2.gain_min),
                float(cfg.stage2.gain_max),
            ],
            "stage2_acquisition": (
                "method_specific_capability_recovery"
            ),
            "stage2_requires_alert": bool(cfg.stage2.require_alert),
            "stage2_certificate_alpha": float(
                cfg.stage2.certificate_alpha
            ),
            "stage2_minimum_return": float(
                cfg.stage2.minimum_return
            ),
        },
        **dict(aggregate),
        "config": OmegaConf.to_container(cfg, resolve=False),
    }
    write_csv(trials_path, trial_rows)
    write_csv(stage2_path, stage2_rows)
    if bool(cfg.mujoco.save_trajectories):
        write_csv(trajectories_path, trajectory_rows)
    write_json(summary_path, summary)
    return summary
