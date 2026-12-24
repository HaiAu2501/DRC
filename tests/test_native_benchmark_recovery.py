from __future__ import annotations

from src.experiments.native_benchmarks import (
    _evaluate_cartpole,
    _pulse_repetitions,
    _rollout_cartpole_metrics,
    _rollout_classic,
    _rollout_inventory,
)


def test_discrete_recovery_adds_more_pulses_for_lower_effectiveness() -> None:
    assert _pulse_repetitions(1.0) == 1
    assert _pulse_repetitions(0.75) < _pulse_repetitions(0.25)
    assert _pulse_repetitions(0.01) == 6


def test_exp09_continuous_recovery_changes_native_control_outcome() -> None:
    recovered = _rollout_classic(
        "pendulum",
        true_mechanism=1,
        true_gain=0.25,
        predicted_mechanism=1,
        estimated_gain=0.25,
        seed=17,
        horizon=200,
    )
    uncorrected = _rollout_classic(
        "pendulum",
        true_mechanism=1,
        true_gain=0.25,
        predicted_mechanism=-1,
        estimated_gain=1.0,
        seed=17,
        horizon=200,
    )
    assert recovered["return"] > uncorrected["return"]
    assert recovered["control_effort"] > uncorrected["control_effort"]


def test_exp12_order_up_to_recovery_improves_severe_yield_service() -> None:
    recovered = _rollout_inventory(
        "inventory_backlog",
        true_mechanism=1,
        true_gain=0.40,
        predicted_mechanism=1,
        estimated_gain=0.40,
        seed=17,
        periods=60,
        demand_stress=1.0,
    )
    uncorrected = _rollout_inventory(
        "inventory_backlog",
        true_mechanism=1,
        true_gain=0.40,
        predicted_mechanism=-1,
        estimated_gain=1.0,
        seed=17,
        periods=60,
        demand_stress=1.0,
    )
    assert recovered["return"] > uncorrected["return"]
    assert recovered["otif"] > uncorrected["otif"]
    assert recovered["fill_rate"] > uncorrected["fill_rate"]
    assert recovered["shortage_cvar95"] < uncorrected["shortage_cvar95"]
    assert recovered["bullwhip_ratio"] < 50.0


def test_native_hypothesis_index_maps_to_dormant_mechanism() -> None:
    result = _evaluate_cartpole(
        "n1_cartpole_allocation",
        true_hypothesis=2,
        true_gain=0.35,
        predicted_mechanism=1,
        estimated_gain=0.35,
        seed=17,
        parameters={},
        smoke=True,
    )
    assert result["stability_regret"] == 0.0
    assert result["deployed_return"] == result["oracle_return"]


def test_cartpole_gain_recovery_restores_asymmetric_force_balance() -> None:
    recovered = _rollout_cartpole_metrics(
        true_mechanism=1,
        true_gain=0.20,
        predicted_mechanism=1,
        estimated_gain=0.20,
        seed=17,
        horizon=500,
    )
    uncorrected = _rollout_cartpole_metrics(
        true_mechanism=1,
        true_gain=0.20,
        predicted_mechanism=-1,
        estimated_gain=1.0,
        seed=17,
        horizon=500,
    )
    assert recovered["survival_steps"] == 500.0
    assert recovered["survival_steps"] > uncorrected["survival_steps"]
    assert recovered["impulse_imbalance"] < uncorrected["impulse_imbalance"]
