from __future__ import annotations

import json
from pathlib import Path

from src.experiments.aggregate import aggregate_experiment
from src.experiments.runner import _compose_config, _output_directory
from src.experiments.specs import TABLE1_METHODS, get_experiment


def test_every_experiment_has_table1_methods_and_five_seeds() -> None:
    assert TABLE1_METHODS == (
        "random",
        "bayes_risk",
        "bandit_qcd",
        "sept",
        "asid_fim",
        "opax",
        "task_oed",
        "ours",
    )
    for number in (*range(1, 11), 12):
        spec = get_experiment(number)
        assert spec.methods == TABLE1_METHODS
        assert spec.seeds == (0, 1, 2, 3, 4)
        assert spec.settings
        assert spec.environments


def test_exp_n1_is_directional_cartpole() -> None:
    expected = {101: ("exp_N1", "n1_cartpole_allocation")}
    for number, (experiment_id, environment) in expected.items():
        spec = get_experiment(number)
        assert spec.experiment_id == experiment_id
        assert spec.backend == "native"
        assert spec.environments == (environment,)
        assert spec.primary_metric == "stability_regret_mean"
        assert spec.primary_mode == "min"
        assert all(
            "native.stage2_budget=0" in setting.overrides
            for setting in spec.settings
        )


def test_exp12_uses_native_inventory_benchmarks() -> None:
    expected_environments = {
        12: ("inventory_backlog", "inventory_lost_sales", "supply_network"),
    }
    for number, environments in expected_environments.items():
        spec = get_experiment(number)
        assert spec.backend == "native"
        assert spec.environments == environments


def test_exp_n6_is_directional_pendulum() -> None:
    spec = get_experiment(106)
    assert spec.experiment_id == "exp_N6"
    assert spec.environments == ("n6_pendulum",)
    assert spec.primary_metric == "overall_regret_mean"
    assert spec.primary_mode == "min"
    assert all("native.stage2_budget=0" in setting.overrides for setting in spec.settings)


def test_exp09_is_classic_control() -> None:
    spec = get_experiment(9)
    assert spec.backend == "native"
    assert spec.environments == ("pendulum", "acrobot")
    assert all(
        "native.stage2_budget=0" in setting.overrides
        for setting in spec.settings
    )


def test_exp_n7_is_unseen_severity_with_transport_controls() -> None:
    from src.experiments.cross_physics import (
        CALIBRATION_GAIN,
        _setting_parameters,
    )

    spec = get_experiment(107)
    assert spec.experiment_id == "exp_N7"
    assert spec.backend == "cross_physics"
    assert spec.environments == ("bipedal_walker", "bipedal_walker_hardcore")
    assert spec.methods[: len(TABLE1_METHODS)] == TABLE1_METHODS
    assert set(spec.methods) - set(TABLE1_METHODS) == {
        "matched_pulse",
        "ours_nogate",
    }
    budgets = set()
    for setting in spec.settings:
        parameters = _setting_parameters(setting)
        # Every realized severity must be absent from the calibration channel.
        assert parameters["changed_gain"] != CALIBRATION_GAIN
        budgets.add(int(parameters["stage2_budget"]))
    assert budgets == {0, 1}


def test_ours_nogate_disables_only_the_evidence_gate() -> None:
    base = ["paths.root=/tmp/drc", "env=hopper"]
    ours = _compose_config([*base, "monitor=ours"]).monitor
    nogate = _compose_config([*base, "monitor=ours_nogate"]).monitor
    assert ours.min_log_likelihood_ratio == 0.0
    assert nogate.min_log_likelihood_ratio < -1.0
    differing = {
        key
        for key in ours
        if key not in {"name", "min_log_likelihood_ratio"}
        and ours[key] != nogate[key]
    }
    assert not differing


def test_exp01_layout_and_other_experiments_group_settings() -> None:
    exp01 = get_experiment(1)
    baseline = exp01.settings[0]
    path = _output_directory(exp01, baseline, "hopper", "ours", 3)
    assert path.parts[-2:] == (
        "hopper",
        "hopper_ours_seed3",
    )
    assert path.parent.parent.name == "exp_01"

    exp02 = get_experiment(2)
    severity = exp02.settings[0]
    path = _output_directory(exp02, severity, "hopper", "ours", 3)
    assert path.parts[-3:] == (
        severity.slug,
        "hopper",
        "hopper_ours_seed3",
    )
    assert path.parent.parent.parent.name == "exp_02"


def test_unseen_severity_separates_calibration_and_true_gain() -> None:
    setting = get_experiment(3).settings[-1]
    cfg = _compose_config(
        [
            "paths.root=/tmp/drc",
            "env=halfcheetah",
            "monitor=ours",
            *setting.for_environment("halfcheetah"),
        ]
    )
    assert cfg.mujoco.calibration_gain == 0.35
    assert cfg.mujoco.changed_gain == 0.80


def test_aggregate_excludes_methods_outside_table1(tmp_path: Path) -> None:
    for method in ("ours", "matched_pulse"):
        output = tmp_path / method
        output.mkdir()
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "experiment_id": "exp_01",
                    "environment": "hopper",
                    "monitor": method,
                    "seed": 0,
                    "overall_regret_mean": 0.1,
                }
            ),
            encoding="utf-8",
        )
    destination = aggregate_experiment(
        "exp_01",
        tmp_path,
        allowed_methods=TABLE1_METHODS,
    )
    text = destination.read_text(encoding="utf-8")
    assert "ours" in text
    assert "matched_pulse" not in text
