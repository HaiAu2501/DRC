from __future__ import annotations

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from src.monitors import build_monitor
from src.mujoco_readiness.problem import build_monitor_problem
from src.mujoco_readiness.stage2 import RecoveryState
from src.ours import EvidenceGatedMatchedPulseMonitor
from src.readiness.problem import ProbeObservation


def _compose(monitor: str):
    config_directory = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_directory):
        return compose(
            config_name="config",
            overrides=[
                "experiment=smoke",
                "env=hopper",
                f"monitor={monitor}",
            ],
        )


def test_ours_preserves_matched_pulse_stage1_path_exactly() -> None:
    matched_cfg = _compose("matched_pulse")
    ours_cfg = _compose("ours")
    problem = build_monitor_problem(
        ours_cfg,
        action_dim=3,
        gain_coordinate_scales=np.full(3, 0.1),
    )
    matched = build_monitor(matched_cfg.monitor, problem, seed=7)
    ours = build_monitor(ours_cfg.monitor, problem, seed=7)

    for episode in range(16):
        matched.begin_episode(episode, 0)
        ours.begin_episode(episode, 0)
        assert matched.select_probe(episode) == ours.select_probe(episode)
        selected = matched.select_probe(episode)
        if selected is None:
            continue
        candidate = problem.probes[selected]
        outcome = episode % candidate.outcome_count
        common = dict(
            episode=episode,
            mechanism=candidate.mechanism,
            outcome=outcome,
            cost=candidate.cost,
            kind="probe",
            probe_index=selected,
        )
        matched.observe(ProbeObservation(**common))
        ours.observe(
            ProbeObservation(
                **common,
                continuous_value=0.25 * outcome,
            )
        )
        np.testing.assert_array_equal(
            matched.hypothesis_probabilities(),
            ours.hypothesis_probabilities(),
        )


def test_fault_supporting_amplitude_is_transported_to_stage2() -> None:
    cfg = _compose("ours")
    problem = build_monitor_problem(
        cfg,
        action_dim=3,
        gain_coordinate_scales=np.full(3, 0.08),
    )
    monitor = build_monitor(cfg.monitor, problem, seed=0)
    assert isinstance(monitor, EvidenceGatedMatchedPulseMonitor)

    probe_episode = int(monitor.period)
    for episode in range(probe_episode + 1):
        monitor.begin_episode(episode, 0)
    selected = monitor.select_probe(probe_episode)
    assert selected is not None
    candidate = problem.probes[selected]
    channel = problem.probe_channel(candidate)
    log_ratios = np.log(
        channel[candidate.mechanism + 1] / channel[0]
    )
    outcome = int(np.argmax(log_ratios))
    assert log_ratios[outcome] > 0.0
    monitor.observe(
        ProbeObservation(
            episode=probe_episode,
            mechanism=candidate.mechanism,
            outcome=outcome,
            cost=candidate.cost,
            kind="probe",
            probe_index=selected,
            continuous_value=1.0,
        )
    )

    support = RecoveryState.gain_support(
        cfg.stage2.gain_min,
        cfg.stage2.gain_max,
        cfg.stage2.gain_grid_size,
        cfg.mujoco.changed_gain,
    )
    gain_prior = monitor.stage2_gain_prior(support)
    assert gain_prior is not None
    inferred = float(gain_prior[candidate.mechanism] @ support)
    assert abs(inferred - float(cfg.mujoco.changed_gain)) < 0.08
    assert monitor.severity_update_count[candidate.mechanism] == 1


def test_nominal_supporting_bin_does_not_update_severity() -> None:
    cfg = _compose("ours")
    problem = build_monitor_problem(
        cfg,
        action_dim=3,
        gain_coordinate_scales=np.full(3, 0.08),
    )
    monitor = EvidenceGatedMatchedPulseMonitor(cfg.monitor, problem, seed=1)
    candidate = problem.probes[0]
    channel = problem.probe_channel(candidate)
    outcome = int(
        np.argmin(channel[candidate.mechanism + 1] / channel[0])
    )
    before = monitor.conditional_gain_probabilities.copy()
    monitor.observe(
        ProbeObservation(
            episode=0,
            mechanism=candidate.mechanism,
            outcome=outcome,
            cost=candidate.cost,
            kind="probe",
            probe_index=0,
            continuous_value=1.0,
        )
    )
    np.testing.assert_array_equal(
        before,
        monitor.conditional_gain_probabilities,
    )
