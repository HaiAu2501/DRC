from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.mujoco_readiness.stage2 import RecoveryState, weighted_return_lower_bound
from src.readiness.problem import DormantBranchProblem


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_GAIN = 0.35
GAIN_MIN = 0.15
GAIN_MAX = 0.95
GAIN_GRID_SIZE = 17
STAGE2_BUDGET = 1
CERTIFICATE_ALPHA = 0.10
MINIMUM_RETURN = 0.85
ALERT_THRESHOLD = 0.50


def monitor_config(method: str):
    # Local import avoids importing orchestration during package initialization.
    from src.experiments.runner import _compose_config

    return _compose_config(
        [
            f"paths.root={REPOSITORY_ROOT}",
            f"monitor={method}",
            "experiment=paper",
        ]
    ).monitor


def gain_observation_update(
    state: RecoveryState,
    mechanism: int,
    observation: float,
    noise: float,
) -> None:
    support = state.fault_gain_support
    nominal_likelihood = float(
        np.exp(-0.5 * ((observation - 1.0) / noise) ** 2)
    )
    fault_likelihoods = np.exp(-0.5 * np.square((observation - support) / noise))
    conditional_prior = state.conditional_gain_probabilities[mechanism]
    fault_evidence = float(conditional_prior @ fault_likelihoods)
    likelihoods = np.full(
        len(state.hypothesis_probabilities),
        nominal_likelihood,
        dtype=np.float64,
    )
    likelihoods[mechanism + 1] = fault_evidence
    state.hypothesis_probabilities *= np.clip(likelihoods, 1.0e-12, None)
    state.hypothesis_probabilities /= state.hypothesis_probabilities.sum()
    posterior = conditional_prior * np.clip(fault_likelihoods, 1.0e-12, None)
    state.conditional_gain_probabilities[mechanism] = posterior / posterior.sum()
    state.observation_counts[mechanism] += 1


def evaluate_tasks(
    problem: DormantBranchProblem,
    state: RecoveryState,
    true_hypothesis: int,
    true_gain: float,
) -> dict[str, float]:
    """Evaluate readiness certificates; domain returns come from native rollouts."""
    gain_mean, gain_second = state.gain_moments()
    corrections = gain_mean / np.maximum(gain_second, 1.0e-8)
    expected_regret = 0.0
    changed_return = float("nan")
    changed_gain_error = float("nan")
    certificate_violations = 0.0
    accepted_mass = 0.0
    readiness_coverage = 0.0
    selective_return = 0.0
    for mechanism in range(problem.num_mechanisms):
        if mechanism == problem.current_mechanism:
            continue
        actual_gain = true_gain if true_hypothesis == mechanism + 1 else 1.0
        fault_probability = float(state.fault_probabilities[mechanism])
        conditional = state.conditional_gain_probabilities[mechanism]
        support = state.fault_gain_support
        return_values = np.exp(
            -4.0 * np.square(support * corrections[mechanism] - 1.0)
        )
        posterior_values = np.concatenate(
            (
                [math.exp(-4.0 * (corrections[mechanism] - 1.0) ** 2)],
                return_values,
            )
        )
        posterior_probabilities = np.concatenate(
            (
                [1.0 - fault_probability],
                fault_probability * conditional,
            )
        )
        _, lower_bound = weighted_return_lower_bound(
            posterior_values,
            posterior_probabilities,
            CERTIFICATE_ALPHA,
        )
        ready = bool(lower_bound >= MINIMUM_RETURN)
        deployed_correction = corrections[mechanism] if ready else 1.0
        deployed_return = math.exp(
            -4.0 * (actual_gain * deployed_correction - 1.0) ** 2
        )
        weight = float(problem.task_probabilities[mechanism])
        expected_regret += weight * (1.0 - deployed_return)
        selective_return += weight * deployed_return
        readiness_coverage += weight * float(ready)
        if ready:
            accepted_mass += weight
            certificate_violations += weight * float(deployed_return < lower_bound)
        if true_hypothesis == mechanism + 1:
            changed_return = deployed_return
            changed_gain_error = abs(float(gain_mean[mechanism]) - true_gain)
    return {
        "certificate_model_regret": expected_regret,
        "selective_future_regret": expected_regret,
        "certificate_changed_task_return": changed_return,
        "stage2_changed_gain_error_after": changed_gain_error,
        "selective_future_return": selective_return,
        "stage2_readiness_coverage": readiness_coverage,
        "stage2_certificate_violation_mass": certificate_violations,
        "stage2_accepted_task_mass": accepted_mass,
    }


def finite_mean(rows: list[dict[str, float]], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else float("nan")


def discrete_crps(
    support: np.ndarray,
    probabilities: np.ndarray,
    truth: float,
) -> float:
    """CRPS of a discrete predictive distribution over actuator gains.

    Unlike the posterior-mean absolute error, this rewards a belief that is
    both correctly centred and concentrated, which is exactly the quantity
    evidence transport targets.
    """
    points = np.asarray(support, dtype=np.float64)
    weights = np.asarray(probabilities, dtype=np.float64)
    weights = weights / max(float(weights.sum()), 1.0e-12)
    first = float(weights @ np.abs(points - float(truth)))
    spread = float(
        weights @ np.abs(points[:, None] - points[None, :]) @ weights
    )
    return first - 0.5 * spread
