from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from src.monitors import build_monitor
from src.readiness.problem import (
    DormantBranchProblem,
    ProbeCandidate,
    ProbeObservation,
)


def _compose(*overrides: str):
    config_directory = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_directory):
        return compose(
            config_name="config",
            overrides=["experiment=smoke", *overrides],
        )


def _problem() -> DormantBranchProblem:
    """Five mechanisms with binary probes; mechanism 0 is the current one."""
    probabilities = np.asarray([0.0, 0.25, 0.25, 0.25, 0.25])
    problem = DormantBranchProblem(
        num_mechanisms=5,
        current_mechanism=0,
        change_probabilities=probabilities,
        task_probabilities=np.asarray([0.0, 0.10, 0.20, 0.30, 0.40]),
        task_severities=np.asarray([0.0, 1.0, 1.5, 2.0, 3.0]),
        no_change_probability=0.0,
        probes=tuple(
            ProbeCandidate(
                index=mechanism,
                mechanism=mechanism,
                length=length,
                cost=0.01 * length,
                nominal_probabilities=(0.9, 0.1),
                changed_probabilities=(0.1, 0.9),
            )
            for mechanism, length in enumerate((1, 2, 3, 5, 8))
            if mechanism != 0
        ),
        decision_thresholds=None,
        passive_positive_if_nominal=0.05,
        passive_positive_if_changed=0.95,
        change_episode_min=20,
        change_episode_max=40,
        reveal_episode_min=70,
        reveal_episode_max=100,
        minimum_reveal_gap=25,
    )
    problem.validate()
    return problem


def test_dormant_change_is_passively_unidentifiable() -> None:
    problem = _problem()
    dormant_hypothesis = problem.probes[0].mechanism + 1
    nominal_rng = np.random.default_rng(17)
    changed_rng = np.random.default_rng(17)
    nominal = [
        problem.sample_passive_observation(episode, 0, nominal_rng).outcome
        for episode in range(100)
    ]
    changed = [
        problem.sample_passive_observation(
            episode,
            dormant_hypothesis,
            changed_rng,
        ).outcome
        for episode in range(100)
    ]
    assert nominal == changed


def test_active_information_monitor_targets_a_probe() -> None:
    cfg = _compose("monitor=opax")
    problem = _problem()
    monitor = build_monitor(cfg.monitor, problem, seed=0)
    monitor.begin_episode(0, 0)
    selected = monitor.select_probe(0)
    assert selected is not None
    assert 0 <= selected < len(problem.probes)


def test_asid_fim_prefers_the_largest_a_optimal_reduction() -> None:
    cfg = _compose("monitor=asid_fim")
    base = _problem()
    probes = tuple(
        replace(candidate, cost=0.05)
        for candidate in base.probes
    )
    channels = np.tile(
        np.asarray([0.5, 0.5], dtype=np.float64),
        (len(probes), base.num_mechanisms + 1, 1),
    )
    effects = (0.02, 0.04, 0.45, 0.08)
    for position, (candidate, effect) in enumerate(
        zip(probes, effects, strict=True)
    ):
        channels[position, candidate.mechanism + 1] = (
            0.5 - effect,
            0.5 + effect,
        )
    problem = replace(
        base,
        probes=probes,
        probe_hypothesis_probabilities=channels,
    )
    problem.validate()
    monitor = build_monitor(cfg.monitor, problem, seed=0)
    monitor.begin_episode(0, 0)
    assert monitor.select_probe(0) == 2


def test_asid_fim_accounts_for_selected_probe_information() -> None:
    cfg = _compose("monitor=asid_fim")
    problem = _problem()
    monitor = build_monitor(cfg.monitor, problem, seed=0)
    monitor.begin_episode(0, 0)
    selected = monitor.select_probe(0)
    assert selected is not None
    before = monitor.diagnostics()["design_precision_trace"]
    candidate: ProbeCandidate = problem.probes[selected]
    monitor.observe(
        ProbeObservation(
            episode=0,
            mechanism=candidate.mechanism,
            outcome=1,
            cost=candidate.cost,
            kind="probe",
            probe_index=selected,
        )
    )
    after = monitor.diagnostics()["design_precision_trace"]
    assert after > before


def test_bayesian_decision_uses_operational_confidence() -> None:
    cfg = _compose("monitor=opax")
    problem = _problem()
    monitor = build_monitor(cfg.monitor, problem, seed=0)
    monitor.belief[:] = 0.0
    monitor.belief[0] = 0.02
    monitor.belief[1] = 0.98
    assert monitor.decisions()[0] == 0
    monitor.belief[0] = 0.005
    monitor.belief[1] = 0.995
    assert monitor.decisions()[0] == 1


def test_mujoco_problem_can_override_with_bayes_loss_thresholds() -> None:
    cfg = _compose("monitor=opax")
    base_problem = _problem()
    thresholds = np.full(base_problem.num_mechanisms, 0.7)
    problem = replace(base_problem, decision_thresholds=thresholds)
    monitor = build_monitor(cfg.monitor, problem, seed=0)
    monitor.belief[:] = 0.0
    monitor.belief[0] = 0.4
    monitor.belief[1] = 0.6
    assert monitor.decisions()[0] == 0
    monitor.belief[0] = 0.2
    monitor.belief[1] = 0.8
    assert monitor.decisions()[0] == 1


def test_schedule_hazard_matches_no_change_mass() -> None:
    problem = _problem()
    survival = 1.0
    for episode in range(
        problem.change_episode_min,
        problem.change_episode_max + 1,
    ):
        survival *= 1.0 - problem.change_hazard_at(episode)
    assert np.isclose(survival, problem.no_change_probability)
