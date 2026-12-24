from __future__ import annotations

import numpy as np

from src.readiness.problem import DormantBranchProblem, ProbeCandidate


def _normalized(values) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    total = float(array.sum())
    if total <= 0.0:
        raise ValueError("Probability vector must have positive mass.")
    return array / total


def build_monitor_problem(
    cfg,
    action_dim: int,
    nominal_distributions: np.ndarray | None = None,
    changed_distributions: np.ndarray | None = None,
    decision_thresholds: np.ndarray | None = None,
    probe_hypothesis_probabilities: np.ndarray | None = None,
    gain_coordinate_scales: np.ndarray | None = None,
) -> DormantBranchProblem:
    mechanisms = cfg.env.mechanisms
    current = int(mechanisms.current)
    change_probabilities = _normalized(mechanisms.change_probabilities)
    task_probabilities = _normalized(mechanisms.task_probabilities)
    severities = np.asarray(list(mechanisms.task_severities), dtype=np.float64)
    for name, values in (
        ("change_probabilities", change_probabilities),
        ("task_probabilities", task_probabilities),
        ("task_severities", severities),
    ):
        if values.shape != (action_dim,):
            raise ValueError(
                f"{cfg.env.name}.{name} must have {action_dim} entries."
            )
    if change_probabilities[current] != 0.0:
        raise ValueError("Current actuator must have zero dormant-change probability.")
    probe_cost = float(cfg.mujoco.probe_step_cost) * int(
        cfg.mujoco.probe_horizon
    )
    if nominal_distributions is None:
        nominal_positive = float(
            cfg.mujoco.get("probe_positive_if_nominal", 0.1)
        )
        nominal_distributions = np.tile(
            np.asarray([1.0 - nominal_positive, nominal_positive]),
            (action_dim, 1),
        )
    if changed_distributions is None:
        changed_positive = float(
            cfg.mujoco.get("probe_positive_if_changed", 0.9)
        )
        changed_distributions = np.tile(
            np.asarray([1.0 - changed_positive, changed_positive]),
            (action_dim, 1),
        )
    nominal_distributions = np.asarray(
        nominal_distributions,
        dtype=np.float64,
    )
    changed_distributions = np.asarray(
        changed_distributions,
        dtype=np.float64,
    )
    if (
        nominal_distributions.ndim != 2
        or nominal_distributions.shape[0] != action_dim
        or changed_distributions.shape != nominal_distributions.shape
    ):
        raise ValueError(
            "Calibrated outcome distributions must have shape "
            "(action_dim, outcome_count)."
        )
    if (
        np.any(nominal_distributions <= 0.0)
        or np.any(changed_distributions <= 0.0)
    ):
        raise ValueError("Calibrated outcome probabilities must be positive.")
    nominal_distributions /= nominal_distributions.sum(axis=1, keepdims=True)
    changed_distributions /= changed_distributions.sum(axis=1, keepdims=True)
    if decision_thresholds is None:
        decision_thresholds = np.full(action_dim, 0.5, dtype=np.float64)
    decision_thresholds = np.asarray(
        decision_thresholds,
        dtype=np.float64,
    )
    if decision_thresholds.shape != (action_dim,):
        raise ValueError("Decision thresholds must match action dimension.")
    probes = tuple(
        ProbeCandidate(
            index=mechanism,
            mechanism=mechanism,
            length=int(cfg.mujoco.probe_horizon),
            cost=probe_cost,
            nominal_probabilities=tuple(
                float(value)
                for value in nominal_distributions[mechanism]
            ),
            changed_probabilities=tuple(
                float(value)
                for value in changed_distributions[mechanism]
            ),
        )
        for mechanism in range(action_dim)
        if mechanism != current
    )
    problem = DormantBranchProblem(
        num_mechanisms=action_dim,
        current_mechanism=current,
        change_probabilities=change_probabilities,
        task_probabilities=task_probabilities,
        task_severities=severities,
        no_change_probability=float(cfg.mujoco.no_change_probability),
        probes=probes,
        decision_thresholds=decision_thresholds,
        passive_positive_if_nominal=float(
            cfg.mujoco.passive_positive_if_nominal
        ),
        passive_positive_if_changed=float(
            cfg.mujoco.passive_positive_if_changed
        ),
        change_episode_min=int(cfg.mujoco.change_episode_min),
        change_episode_max=int(cfg.mujoco.change_episode_max),
        reveal_episode_min=int(cfg.mujoco.reveal_episode_min),
        reveal_episode_max=int(cfg.mujoco.reveal_episode_max),
        minimum_reveal_gap=0,
        probe_hypothesis_probabilities=probe_hypothesis_probabilities,
        changed_gain=float(cfg.mujoco.calibration_gain),
        gain_coordinate_scales=(
            None
            if gain_coordinate_scales is None
            else np.asarray(gain_coordinate_scales, dtype=np.float64)
        ),
    )
    problem.validate()
    return problem
