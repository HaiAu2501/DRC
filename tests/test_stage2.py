from __future__ import annotations

import numpy as np

from src.mujoco_readiness.stage2 import (
    RecoveryState,
    weighted_return_lower_bound,
    recovery_entropy,
)
from utils.reporting import format_mujoco_summary


def test_recovery_state_fits_local_gain_after_stage1_localization() -> None:
    state = RecoveryState.from_stage1(
        np.asarray([0.1, 0.0, 0.9]),
        action_dim=2,
        current_mechanism=0,
        gain_min=0.15,
        gain_max=0.95,
        gain_grid_size=9,
        calibrated_gain=0.35,
    )
    mean_before, _ = state.gain_moments()
    entropy_before = recovery_entropy(state)
    errors = np.square(state.fault_gain_support - 0.35)
    state.update(
        mechanism=1,
        nominal_error=0.4,
        fault_errors=errors,
        relative_temperature=0.01,
        minimum_temperature=1.0e-10,
    )
    mean_after, _ = state.gain_moments()
    assert abs(mean_after[1] - 0.35) < abs(mean_before[1] - 0.35)
    assert recovery_entropy(state) < entropy_before


def test_recovery_state_accepts_stage1_effectiveness_prior() -> None:
    support = RecoveryState.gain_support(0.15, 0.95, 9, 0.35)
    prior = np.full((2, len(support)), 1.0e-6)
    prior[:, np.argmin(np.abs(support - 0.35))] = 1.0
    state = RecoveryState.from_stage1(
        np.asarray([0.1, 0.0, 0.9]),
        action_dim=2,
        current_mechanism=0,
        gain_min=0.15,
        gain_max=0.95,
        gain_grid_size=9,
        calibrated_gain=0.35,
        conditional_gain_probabilities=prior,
    )
    assert np.isclose(
        state.conditional_gain_probabilities[1].sum(),
        1.0,
    )
    assert np.argmax(state.conditional_gain_probabilities[1]) == np.argmin(
        np.abs(support - 0.35)
    )


def test_console_summary_is_stage_oriented_and_does_not_dump_config() -> None:
    summary = {
        "environment": "ant",
        "monitor": "matched_pulse",
        "seed": 0,
        "trials": 10,
        "detected_before_reveal_mean": 0.8,
        "detection_delay_mean": 3.0,
        "no_change_false_alarm_mean": 0.05,
        "stage1_probe_count_mean": 2.0,
        "stage1_probe_cost_mean": 0.16,
        "stage2_triggered_mean": 0.8,
        "stage2_probe_count_mean": 1.0,
        "stage2_readiness_coverage_mean": 0.7,
        "stage2_selective_risk": 0.02,
        "changed_task_deployed_return_mean": 0.9,
        "changed_task_abstained_mean": 0.1,
        "overall_regret_mean": 0.2,
        "overall_interaction_cost_mean": 0.24,
        "stage2_certificate_violation_rate": 0.01,
        "config": {"large": "payload"},
    }
    rendered = format_mujoco_summary(summary, "/tmp/results")
    assert "Stage 1" in rendered
    assert "Stage 2" in rendered
    assert "Overall" in rendered
    assert '"config"' not in rendered


def test_return_bound_penalizes_fault_uncertainty() -> None:
    returns = np.asarray([0.95, 0.60])
    mean, lower_bound = weighted_return_lower_bound(
        returns, np.asarray([0.5, 0.5]), 0.1
    )
    assert 0.60 < mean < 0.95
    assert 0.0 <= lower_bound < mean
    certain_mean, certain_bound = weighted_return_lower_bound(
        returns, np.asarray([0.0, 1.0]), 0.1
    )
    assert np.isclose(certain_mean, 0.60)
    assert np.isclose(certain_bound, 0.60)
