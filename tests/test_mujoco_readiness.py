from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from src.mujoco_readiness import evaluate_mujoco_readiness
from src.mujoco_readiness.problem import build_monitor_problem
from src.mujoco_readiness.runner import (
    _binary_auc,
    _fit_binary_threshold,
    _is_positive,
    _stratified_changed_mechanisms,
)
from src.mujoco_readiness.simulation import (
    execute_trajectory,
    mechanism_sequence,
)
from src.mujoco_readiness.scoring import (
    matched_signature_coordinate,
    matched_signature_score,
)
from utils.envs import make_env, snapshot_env


def _compose(*overrides: str):
    config_directory = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_directory):
        return compose(
            config_name="config",
            overrides=["experiment=smoke", *overrides],
        )


@pytest.mark.parametrize(
    ("environment", "action_dim"),
    (
        ("halfcheetah", 6),
        ("walker2d", 6),
        ("ant", 8),
        ("hopper", 3),
        ("swimmer", 2),
        ("humanoid", 17),
    ),
)
def test_mujoco_environment_config_matches_action_space(
    environment: str,
    action_dim: int,
) -> None:
    cfg = _compose(f"env={environment}")
    env = make_env(cfg.env)
    try:
        assert env.action_space.shape == (action_dim,)
        problem = build_monitor_problem(cfg, action_dim)
        assert problem.num_mechanisms == action_dim
        assert len(problem.probes) == action_dim - 1
    finally:
        env.close()


def test_mujoco_output_path_is_grouped_by_environment() -> None:
    cfg = _compose(
        "env=hopper",
        "monitor=matched_pulse",
        "paths.root=/tmp/drc",
    )
    assert cfg.paths.experiment_dir == (
        "/tmp/drc/artifacts/exp_01/"
        "hopper/hopper_matched_pulse_seed0"
    )


def test_dormant_actuator_is_exactly_invisible_to_passive_actions() -> None:
    cfg = _compose()
    env = make_env(cfg.env)
    env.reset(seed=0)
    snapshot = snapshot_env(env)
    action_dim = env.action_space.shape[0]
    actions = mechanism_sequence(action_dim, 0, horizon=8, amplitude=0.2)
    nominal = np.ones(action_dim, dtype=np.float32)
    changed = nominal.copy()
    changed[1] = 0.5
    nominal_trajectory = execute_trajectory(
        env,
        snapshot,
        actions,
        nominal,
    )
    changed_trajectory = execute_trajectory(
        env,
        snapshot,
        actions,
        changed,
    )
    env.close()
    np.testing.assert_allclose(
        nominal_trajectory.observations,
        changed_trajectory.observations,
        atol=0.0,
        rtol=0.0,
    )


def test_binary_auc_separates_shifted_probe_scores() -> None:
    nominal = np.asarray([0.0, 0.1, 0.2])
    changed = np.asarray([0.8, 0.9, 1.0])
    assert _binary_auc(nominal, changed) == 1.0
    assert _binary_auc(nominal, nominal) == 0.5


def test_matched_signature_score_preserves_direction() -> None:
    nominal = np.zeros((3, 2), dtype=np.float64)
    target = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    aligned = 0.5 * target
    orthogonal = np.asarray([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    assert matched_signature_score(aligned, nominal, target) > 0.0
    assert matched_signature_score(orthogonal, nominal, target) == 0.0
    assert matched_signature_coordinate(aligned, nominal, target) == 0.5


def test_binary_threshold_handles_reversed_residual_direction() -> None:
    nominal = np.asarray([0.8, 0.9, 1.0])
    changed = np.asarray([0.0, 0.1, 0.2])
    threshold, higher_is_changed = _fit_binary_threshold(
        nominal,
        changed,
        false_positive_rate=0.05,
    )
    assert not higher_is_changed
    assert all(
        _is_positive(value, threshold, higher_is_changed) == 0
        for value in nominal
    )
    assert all(
        _is_positive(value, threshold, higher_is_changed) == 1
        for value in changed
    )


def test_mujoco_trials_are_stratified_over_fault_hypotheses() -> None:
    cfg = _compose()
    problem = build_monitor_problem(cfg, action_dim=6)
    hypotheses = _stratified_changed_mechanisms(
        cfg,
        problem,
        trial_count=100,
        seed=0,
    )
    assert np.sum(hypotheses < 0) == 20
    assert [np.sum(hypotheses == mechanism) for mechanism in range(6)] == [
        0,
        16,
        16,
        16,
        16,
        16,
    ]


def test_full_cross_fault_calibration_budget_is_equal_across_probe_designs(
    tmp_path: Path,
) -> None:
    summaries = {}
    for monitor_name in (
        "random",
        "asid_fim",
        "matched_pulse",
        "ours",
    ):
        cfg = _compose(f"monitor={monitor_name}")
        output_directory = tmp_path / monitor_name
        with open_dict(cfg):
            cfg.paths.experiment_dir = str(output_directory)
            cfg.mujoco.save_trajectories = False
        summaries[monitor_name] = evaluate_mujoco_readiness(cfg)

    random_protocol = summaries["random"]["comparison_protocol"]
    asid_protocol = summaries["asid_fim"]["comparison_protocol"]
    ours_protocol = summaries["ours"]["comparison_protocol"]
    matched_protocol = summaries["matched_pulse"]["comparison_protocol"]
    assert random_protocol["probe_channel"] == "held_out_full_cross_fault"
    assert (
        random_protocol["calibration_real_trajectories"]
        == ours_protocol["calibration_real_trajectories"]
        == asid_protocol["calibration_real_trajectories"]
    )
    assert (
        random_protocol["calibration_real_transitions"]
        == ours_protocol["calibration_real_transitions"]
        == asid_protocol["calibration_real_transitions"]
    )
    assert (
        matched_protocol["calibration_real_transitions"]
        == ours_protocol["calibration_real_transitions"]
    )
    assert (
        matched_protocol["calibration_model_rollouts"]
        == ours_protocol["calibration_model_rollouts"]
        == asid_protocol["calibration_model_rollouts"]
    )
    assert (
        random_protocol["comparison_group"]
        == ours_protocol["comparison_group"]
        == asid_protocol["comparison_group"]
        == "equal_budget_active"
    )
    assert matched_protocol["probe_score"] == "matched_signature"
    assert asid_protocol["probe_score"] == "matched_signature"
    assert ours_protocol["probe_score"] == "matched_signature"


def test_stage2_recovers_local_dynamics_with_bounded_interactions(
    tmp_path: Path,
) -> None:
    cfg = _compose("env=hopper", "monitor=matched_pulse")
    with open_dict(cfg):
        cfg.paths.experiment_dir = str(tmp_path / "stage2")
        cfg.mujoco.save_trajectories = False
        cfg.stage2.require_alert = False
        cfg.stage2.interaction_budget = 2
    summary = evaluate_mujoco_readiness(cfg)
    assert summary["stage2_triggered_mean"] == 1.0
    assert summary["stage2_probe_count_mean"] == 2.0
    assert summary["stage2_probe_steps_mean"] == (
        2 * cfg.mujoco.probe_horizon
    )
    assert (
        summary["stage2_changed_gain_error_after_mean"]
        < summary["stage2_changed_gain_error_before_mean"]
    )
    assert (
        summary["stage2_recovery_entropy_after_mean"]
        < summary["stage2_recovery_entropy_before_mean"]
    )
