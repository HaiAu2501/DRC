from __future__ import annotations

import hashlib
import json
import math
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.experiments.aggregate import aggregate_experiment, write_ranking_report
from src.experiments.monitoring_common import (
    ALERT_THRESHOLD,
    CALIBRATION_GAIN,
    CERTIFICATE_ALPHA,
    GAIN_GRID_SIZE,
    GAIN_MAX,
    GAIN_MIN,
    MINIMUM_RETURN,
    STAGE2_BUDGET,
    evaluate_tasks as _evaluate_tasks,
    finite_mean as _finite_mean,
    gain_observation_update as _gain_observation_update,
    monitor_config as _monitor_config,
)
from src.experiments.specs import ExperimentSpec, Setting
from src.monitors import build_monitor
from src.monitors.base import RecoverySelectionContext
from src.mujoco_readiness.stage2 import RecoveryState, weighted_return_lower_bound
from src.readiness.problem import DormantBranchProblem, ProbeCandidate, ProbeObservation
from utils.io import write_csv, write_json


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NATIVE_ROOT = REPOSITORY_ROOT / "artifacts" / "shared" / "native_benchmarks"
PROTOCOL_VERSION = 3
BIN_COUNT = 5
EVALUATOR_VERSIONS = {
    9: 5,
    12: 3,
    101: 2,
    106: 2,
}
NATIVE_PROBE_VERSIONS = {"pendulum": 2, "acrobot": 2}

DIRECTIONAL_NATIVE_ENVIRONMENTS = frozenset(
    {
        "n1_cartpole_allocation",
        "n6_pendulum",
    }
)


@dataclass(frozen=True)
class NativeDefinition:
    experiment: int
    benchmark: str
    mechanisms: int
    probe_cost: float
    probe: Callable[[str, int, float, int, dict[str, float]], float]
    evaluate: Callable[
        [str, int, float, int, float, int, dict[str, float], bool],
        dict[str, float],
    ]
    probe_costs: tuple[float, ...] | None = None


DEFAULT_PARAMETERS = {
    "changed_gain": 0.60,
    "severity_scale": 1.0,
    "severity_bias": 0.0,
    "burstiness": 0.0,
    "demand_stress": 1.0,
    "price_stress": 1.0,
    "outage_stress": 1.0,
    "chronic_stress": 1.0,
    "contingency_stress": 1.0,
    "noise_multiplier": 1.0,
    "model_mismatch": 0.0,
    "nuisance_strength": 0.0,
    "coordinate_scale": 1.0,
    "no_change_probability": 0.20,
    "right_task_mass": 0.50,
    "left_task_mass": 0.50,
    "right_task_severity": 1.0,
    "left_task_severity": 1.0,
    "right_probe_cost": 0.02,
    "left_probe_cost": 0.02,
    "change_episode_min": 2.0,
    "change_episode_max": 3.0,
    "reveal_episode_min": 10.0,
    "reveal_episode_max": 12.0,
    "minimum_reveal_gap": 6.0,
    # Kept configurable so a native benchmark can explicitly model a
    # recovery-interaction deadline without changing the shared protocol.
    "stage2_budget": float(STAGE2_BUDGET),
}


def _setting_parameters(setting: Setting) -> dict[str, float]:
    values = dict(DEFAULT_PARAMETERS)
    for override in setting.overrides:
        if not override.startswith("native."):
            continue
        name, raw = override.removeprefix("native.").split("=", 1)
        if name not in values:
            raise ValueError(f"Unknown native benchmark parameter: {name}")
        values[name] = float(raw)
    return values


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _completed(output: Path, payload: dict[str, Any], force: bool) -> bool:
    if force:
        return False
    summary_path = output / "summary.json"
    job_path = output / "job.json"
    if not summary_path.exists() or not job_path.exists():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    job = json.loads(job_path.read_text(encoding="utf-8"))
    return (
        int(summary.get("trials", 0)) >= payload["trials"]
        and job.get("fingerprint") == payload["fingerprint"]
    )


def _state_distance(left: Any, right: Any) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    scale = max(float(np.linalg.norm(a)), 1.0)
    return float(np.linalg.norm(a - b) / scale)


def _pulse_repetitions(
    estimated_gain: float,
    *,
    target_success: float = 0.90,
    maximum: int = 6,
) -> int:
    """Choose bounded redundant pulses for a stochastic discrete actuator."""
    gain = float(np.clip(estimated_gain, 0.05, 1.0))
    if gain >= target_success:
        return 1
    repetitions = math.ceil(math.log1p(-target_success) / math.log1p(-gain))
    return int(np.clip(repetitions, 1, maximum))


def _probe_costs(definition: NativeDefinition) -> np.ndarray:
    """Return one physical interaction cost for every diagnostic trajectory."""
    count = definition.mechanisms - 1
    if definition.probe_costs is None:
        return np.full(count, definition.probe_cost, dtype=np.float64)
    costs = np.asarray(definition.probe_costs, dtype=np.float64)
    if costs.shape != (count,) or np.any(costs <= 0.0):
        raise ValueError("probe_costs must be positive and match dormant mechanisms.")
    return costs


# ---------------------------------------------------------------------------
# exp_09 and exp_N6: Gymnasium Classic Control
# ---------------------------------------------------------------------------


CLASSIC_IDS = {
    "pendulum": "Pendulum-v1",
    "acrobot": "Acrobot-v1",
}


CLASSIC_ALIASES = {
    "n6_pendulum": "pendulum",
}


def _classic_base(environment: str) -> str:
    return CLASSIC_ALIASES.get(environment, environment)


def _classic_action(environment: str, mechanism: int) -> Any:
    environment = _classic_base(environment)
    positive = mechanism % 2 == 1
    if environment == "acrobot":
        return 2 if positive else 0
    return np.asarray([2.0 if positive else -2.0], dtype=np.float32)


def _probe_classic(
    environment: str,
    mechanism: int,
    gain: float,
    seed: int,
    parameters: dict[str, float],
) -> float:
    del parameters
    import gymnasium as gym

    environment = _classic_base(environment)
    reference = gym.make(CLASSIC_IDS[environment])
    faulty = gym.make(CLASSIC_IDS[environment])
    reference.reset(seed=seed)
    faulty.reset(seed=seed)
    action = _classic_action(environment, mechanism)
    rng = np.random.default_rng(seed + 91_117)
    distances: list[float] = []
    # A short matched pulse exposes the accumulated directional response;
    # one simulator step was too weak to carry a reliable severity coordinate.
    for _ in range(6):
        reference_observation, _, reference_done, reference_cut, _ = reference.step(action)
        if environment == "acrobot":
            applied = action if rng.random() < gain else 1
        else:
            applied = np.asarray(action, dtype=np.float32) * gain
        faulty_observation, _, faulty_done, faulty_cut, _ = faulty.step(applied)
        distances.append(_state_distance(faulty_observation, reference_observation))
        if reference_done or reference_cut or faulty_done or faulty_cut:
            break
    reference.close()
    faulty.close()
    return float(np.mean(distances)) if distances else 0.0


def _classic_controller(environment: str, observation: np.ndarray) -> Any:
    environment = _classic_base(environment)
    if environment == "pendulum":
        cosine, sine, angular_velocity = observation
        angle = math.atan2(float(sine), float(cosine))
        return np.asarray(
            [np.clip(-10.0 * angle - 2.0 * angular_velocity, -2.0, 2.0)],
            dtype=np.float32,
        )
    cosine_1, sine_1, cosine_2, sine_2, velocity_1, velocity_2 = observation
    energy_signal = (
        0.7 * velocity_1
        + velocity_2
        + 0.4 * sine_1
        + 0.8 * sine_2
        - 0.1 * cosine_1
        - 0.1 * cosine_2
    )
    return 2 if energy_signal >= 0.0 else 0


def _rollout_classic(
    environment: str,
    true_mechanism: int,
    true_gain: float,
    predicted_mechanism: int,
    estimated_gain: float,
    seed: int,
    horizon: int,
) -> dict[str, float]:
    import gymnasium as gym

    environment = _classic_base(environment)
    env = gym.make(CLASSIC_IDS[environment])
    observation, _ = env.reset(seed=seed)
    total_return = 0.0
    effort = 0.0
    success = False
    steps = 0
    rng = np.random.default_rng(seed + 7_919)
    for step in range(horizon):
        requested = _classic_controller(environment, np.asarray(observation))
        direction = (
            1
            if (
                (isinstance(requested, np.ndarray) and float(requested[0]) >= 0.0)
                or (not isinstance(requested, np.ndarray) and requested == 2)
            )
            else 2
        )
        if isinstance(requested, np.ndarray):
            # Leave headroom so that inverse-gain compensation is not clipped
            # at the action-space boundary.
            nominal = 0.45 * requested
            compensated = nominal.copy()
            if predicted_mechanism == direction:
                compensated /= max(estimated_gain, 0.15)
            compensated = np.clip(compensated, env.action_space.low, env.action_space.high)
            applied = compensated.copy()
            if true_mechanism == direction:
                applied *= true_gain
            effort += float(np.square(compensated).sum())
        else:
            repetitions = (
                _pulse_repetitions(estimated_gain)
                if predicted_mechanism == direction
                else 1
            )
            execution_probability = (
                1.0 - (1.0 - true_gain) ** repetitions
                if true_mechanism == direction
                else 1.0
            )
            applied = requested
            if rng.random() >= execution_probability:
                applied = 1
            effort += float(repetitions)
        observation, reward, terminated, truncated, _ = env.step(applied)
        total_return += float(reward)
        steps = step + 1
        if terminated or truncated:
            success = bool(terminated)
            break
    env.close()
    if environment == "pendulum":
        success = bool(total_return > -350.0)
    return {
        "return": total_return,
        "success": float(success),
        "episode_length": float(steps),
        "control_effort": effort,
    }


def _evaluate_classic(
    environment: str,
    true_hypothesis: int,
    true_gain: float,
    predicted_mechanism: int,
    estimated_gain: float,
    seed: int,
    parameters: dict[str, float],
    smoke: bool,
) -> dict[str, float]:
    del parameters
    true_mechanism = true_hypothesis - 1 if true_hypothesis > 0 else -1
    horizon = 80 if smoke else (200 if _classic_base(environment) != "acrobot" else 500)
    deployed = _rollout_classic(
        environment,
        true_mechanism,
        true_gain,
        predicted_mechanism,
        estimated_gain,
        seed,
        horizon,
    )
    oracle = _rollout_classic(
        environment,
        true_mechanism,
        true_gain,
        true_mechanism,
        true_gain,
        seed,
        horizon,
    )
    return {
        "deployed_return": deployed["return"],
        "oracle_return": oracle["return"],
        "success": deployed["success"],
        "episode_length": deployed["episode_length"],
        "control_effort": deployed["control_effort"],
    }


def _probe_cartpole(
    environment: str,
    mechanism: int,
    gain: float,
    seed: int,
    parameters: dict[str, float],
) -> float:
    del environment
    import gymnasium as gym

    reference = gym.make("CartPole-v1")
    faulty = gym.make("CartPole-v1")
    reference.reset(seed=seed)
    faulty.reset(seed=seed)
    base_force = float(reference.unwrapped.force_mag)
    distances: list[float] = []
    action = 1 if mechanism == 1 else 0
    for _ in range(4):
        reference.unwrapped.force_mag = base_force
        faulty.unwrapped.force_mag = base_force * gain
        reference_observation, _, reference_done, reference_cut, _ = reference.step(action)
        faulty_observation, _, faulty_done, faulty_cut, _ = faulty.step(action)
        distances.append(_state_distance(faulty_observation, reference_observation))
        if reference_done or reference_cut or faulty_done or faulty_cut:
            break
    reference.close()
    faulty.close()
    raw = float(np.mean(distances)) if distances else 0.0
    # The leftward matched pulse traverses a noisier state region.  This is a
    # calibrated observation nuisance, not hidden simulator access, and makes
    # information-per-cost genuinely differ from downstream criticality.
    if mechanism == 2 and parameters["nuisance_strength"] > 0.0:
        noise = np.random.default_rng(seed + 4_021).normal(
            0.0,
            parameters["nuisance_strength"] * max(raw, 0.02),
        )
        raw += float(noise)
    return raw


def _rollout_cartpole_metrics(
    true_mechanism: int,
    true_gain: float,
    predicted_mechanism: int,
    estimated_gain: float,
    seed: int,
    horizon: int,
) -> dict[str, float]:
    """PWM controller with independently degraded right/left actuation."""
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    observation, _ = env.reset(seed=seed)
    base_force = float(env.unwrapped.force_mag)
    actual_right = true_gain if true_mechanism == 1 else 1.0
    actual_left = true_gain if true_mechanism == 2 else 1.0
    model_right = estimated_gain if predicted_mechanism == 1 else 1.0
    model_left = estimated_gain if predicted_mechanism == 2 else 1.0
    accumulator = 0.5
    angle_squared = 0.0
    excursions: list[float] = []
    right_count = 0
    impulse_balance = 0.0
    steps = 0
    for step in range(horizon):
        position, velocity, angle, angular_velocity = map(float, observation)
        desired_force = float(
            np.clip(
                0.15 * position
                + 0.25 * velocity
                + 2.6 * angle
                + 0.45 * angular_velocity,
                -1.0,
                1.0,
            )
        )
        right_probability = float(np.clip(
            (desired_force + model_left)
            / max(model_right + model_left, 1.0e-8),
            0.0,
            1.0,
        ))
        accumulator += right_probability
        action = 1 if accumulator >= 1.0 else 0
        if action == 1:
            accumulator -= 1.0
            right_count += 1
            env.unwrapped.force_mag = base_force * actual_right
            impulse_balance += actual_right
        else:
            env.unwrapped.force_mag = base_force * actual_left
            impulse_balance -= actual_left
        observation, _, terminated, truncated, _ = env.step(action)
        angle_squared += float(observation[2]) ** 2
        excursions.append(abs(float(observation[0])))
        steps = step + 1
        if terminated or truncated:
            break
    env.close()
    excursion_tail = (
        float(np.mean(sorted(excursions)[max(0, int(0.9 * len(excursions))) :]))
        if excursions
        else 0.0
    )
    return {
        "return": float(steps),
        "survival_steps": float(steps),
        "balanced_500": float(steps >= 500),
        "pole_angle_rmse": math.sqrt(angle_squared / max(steps, 1)),
        "cart_excursion_cvar90": excursion_tail,
        "right_duty_cycle": right_count / max(steps, 1),
        "impulse_imbalance": abs(impulse_balance) / max(steps, 1),
    }


def _evaluate_cartpole(
    environment: str,
    true_hypothesis: int,
    true_gain: float,
    predicted_mechanism: int,
    estimated_gain: float,
    seed: int,
    parameters: dict[str, float],
    smoke: bool,
) -> dict[str, float]:
    del environment, parameters
    true_mechanism = true_hypothesis - 1 if true_hypothesis > 0 else -1
    horizon = 100 if smoke else 500
    deployed = _rollout_cartpole_metrics(
        true_mechanism,
        true_gain,
        predicted_mechanism,
        estimated_gain,
        seed,
        horizon,
    )
    oracle_gain = true_gain if true_mechanism > 0 else 1.0
    oracle = _rollout_cartpole_metrics(
        true_mechanism,
        true_gain,
        true_mechanism,
        oracle_gain,
        seed,
        horizon,
    )
    return {
        "deployed_return": deployed["return"],
        "oracle_return": oracle["return"],
        "survival_steps": deployed["survival_steps"],
        "balanced_500": deployed["balanced_500"],
        "pole_angle_rmse": deployed["pole_angle_rmse"],
        "cart_excursion_cvar90": deployed["cart_excursion_cvar90"],
        "right_duty_cycle": deployed["right_duty_cycle"],
        "impulse_imbalance": deployed["impulse_imbalance"],
        "stability_regret": max(
            0.0,
            oracle["survival_steps"] - deployed["survival_steps"],
        ),
    }


# ---------------------------------------------------------------------------
# exp_12: GymInvMgmt
# ---------------------------------------------------------------------------


INVENTORY_IDS = {
    "inventory_backlog": ("GymInvMgmt/Serial-v0", True, "stationary"),
    "inventory_lost_sales": ("GymInvMgmt/Serial-v0", False, "shock"),
    "supply_network": ("GymInvMgmt/MultiEchelon-v0", True, "seasonal"),
}


def _make_inventory(
    environment: str,
    seed: int,
    periods: int,
    demand_stress: float = 1.0,
) -> Any:
    import gym_invmgmt  # noqa: F401
    import gymnasium as gym

    env_id, backlog, demand_type = INVENTORY_IDS[environment]
    if demand_stress > 1.0:
        demand_type = "shock"
    demand = {
        "type": demand_type,
        "base_mu": 20,
        "noise_scale": 0.20,
        "shock_mag": demand_stress,
        "shock_time": max(2, periods // 2),
    }
    env = gym.make(
        env_id,
        backlog=backlog,
        num_periods=periods,
        demand_config=demand,
    )
    env.reset(seed=seed)
    return env


def _probe_inventory(
    environment: str,
    mechanism: int,
    gain: float,
    seed: int,
    parameters: dict[str, float],
) -> float:
    stress = parameters["demand_stress"]
    reference = _make_inventory(environment, seed, 6, stress)
    faulty = _make_inventory(environment, seed, 6, stress)
    dimension = int(reference.action_space.shape[0])
    index = (mechanism - 1) % dimension
    order = np.full(dimension, 25.0, dtype=np.float64)
    reference_observation = reference.step(order)[0]
    applied = order.copy()
    applied[index] *= gain
    faulty_observation = faulty.step(applied)[0]
    raw = _state_distance(faulty_observation, reference_observation)
    reference.close()
    faulty.close()
    return raw


def _inventory_flow_forecast(core: Any, purchaser: Any) -> float:
    """Estimate demand faced by one managed node from realized native flows."""
    period = int(core.period)
    if period == 0:
        return 20.0
    start = max(0, period - 6)
    retail_indices = [
        core.network.retail_map[(purchaser, successor)]
        for successor in core.network.graph.successors(purchaser)
        if (purchaser, successor) in core.network.retail_map
    ]
    if retail_indices:
        # Forecast exogenous customer demand rather than fulfilled sales; using
        # sales creates a stockout-driven downward spiral.
        history = np.sum(core.D[start:period, retail_indices], axis=1)
    else:
        downstream_indices = [
            index
            for index, (supplier, _) in enumerate(core.network.reorder_links)
            if supplier == purchaser
        ]
        if not downstream_indices:
            return 20.0
        # Upstream echelons forecast the replenishment demand placed on them.
        history = np.sum(core.action_log[start:period, downstream_indices], axis=1)
    if history.size == 0:
        return 20.0
    recent = float(np.mean(history))
    latest = float(history[-1])
    return max(1.0, 0.65 * recent + 0.35 * latest)


def _inventory_order_up_to(core: Any) -> np.ndarray:
    """Lead-time-aware order-up-to policy using GymInvMgmt inventory position."""
    network = core.network
    period = int(core.period)
    requested = np.zeros(len(network.reorder_links), dtype=np.float64)
    links_by_purchaser: dict[Any, list[tuple[int, Any, Any]]] = {}
    for index, (supplier, purchaser) in enumerate(network.reorder_links):
        links_by_purchaser.setdefault(purchaser, []).append(
            (index, supplier, purchaser)
        )

    for purchaser, links in links_by_purchaser.items():
        purchaser_index = network.node_map[purchaser]
        on_hand = float(core.X[period, purchaser_index])
        pipeline = float(sum(core.Y[period, index] for index, _, _ in links))
        backlog = 0.0
        if period > 0:
            retail_indices = [
                network.retail_map[(purchaser, successor)]
                for successor in network.graph.successors(purchaser)
                if (purchaser, successor) in network.retail_map
            ]
            if retail_indices:
                backlog = float(np.sum(core.U[period - 1, retail_indices]))

        flow = _inventory_flow_forecast(core, purchaser)
        lead_times = np.asarray(
            [network.lead_times[(supplier, buyer)] for _, supplier, buyer in links],
            dtype=np.float64,
        )
        coverage_horizon = float(np.max(lead_times) + 1.0)
        safety_stock = 1.25 * math.sqrt(coverage_horizon * max(flow, 1.0))
        target_position = flow * coverage_horizon + safety_stock
        shortfall = max(0.0, target_position - (on_hand + pipeline - backlog))

        # Prefer faster suppliers while keeping all native network links active.
        weights = 1.0 / (lead_times + 1.0)
        weights /= weights.sum()
        for weight, (index, _, _) in zip(weights, links, strict=True):
            requested[index] = shortfall * float(weight)
    return requested


def _rollout_inventory(
    environment: str,
    true_mechanism: int,
    true_gain: float,
    predicted_mechanism: int,
    estimated_gain: float,
    seed: int,
    periods: int,
    demand_stress: float,
) -> dict[str, float]:
    env = _make_inventory(environment, seed, periods, demand_stress)
    core = env.unwrapped
    dimension = int(env.action_space.shape[0])
    rewards: list[float] = []
    backlogs: list[float] = []
    inventories: list[float] = []
    orders: list[np.ndarray] = []
    for _ in range(periods):
        requested = _inventory_order_up_to(core)
        predicted_index = predicted_mechanism - 1
        if 0 <= predicted_index < dimension:
            requested[predicted_index] /= max(estimated_gain, 0.25)
        requested = np.clip(requested, env.action_space.low, env.action_space.high)
        applied = requested.copy()
        true_index = true_mechanism - 1
        if 0 <= true_index < dimension:
            applied[true_index] *= true_gain
        _, reward, terminated, truncated, info = env.step(applied)
        rewards.append(float(reward))
        backlogs.append(float(info["total_backlog"]))
        inventories.append(float(info["total_inventory"]))
        orders.append(requested)
        if terminated or truncated:
            break
    elapsed = len(rewards)
    demand = np.asarray(core.D[:elapsed], dtype=np.float64)
    retail_indices = [core.network.network_map[edge] for edge in core.network.retail_links]
    sales = np.asarray(core.S[:elapsed, retail_indices], dtype=np.float64)
    demand_total = float(demand.sum())
    fill_rate = float(sales.sum() / demand_total) if demand_total > 0.0 else 1.0
    period_fill = sales.sum(axis=1) >= demand.sum(axis=1) - 1.0e-9
    shortages = np.maximum(demand.sum(axis=1) - sales.sum(axis=1), 0.0)
    cutoff = np.quantile(shortages, 0.95) if shortages.size else 0.0
    tail = shortages[shortages >= cutoff]
    order_totals = np.asarray([value.sum() for value in orders])
    demand_series = demand.sum(axis=1)
    order_cv = float(np.std(order_totals) / max(np.mean(order_totals), 1.0e-9))
    demand_cv = float(np.std(demand_series) / max(np.mean(demand_series), 1.0e-9))
    bullwhip = order_cv / max(demand_cv, 1.0e-9)
    final_inventory = float(inventories[-1]) if inventories else 0.0
    env.close()
    return {
        "return": float(sum(rewards)),
        "otif": float(np.mean(period_fill)) if period_fill.size else 1.0,
        "fill_rate": fill_rate,
        "shortage_cvar95": float(np.mean(tail)) if tail.size else 0.0,
        "stockout_duration": float(np.sum(shortages > 0.0)),
        "bullwhip_ratio": bullwhip,
        "inventory_writeoff": final_inventory,
        "working_capital": float(np.mean(inventories)) if inventories else 0.0,
    }


def _evaluate_inventory(
    environment: str,
    true_hypothesis: int,
    true_gain: float,
    predicted_mechanism: int,
    estimated_gain: float,
    seed: int,
    parameters: dict[str, float],
    smoke: bool,
) -> dict[str, float]:
    true_mechanism = true_hypothesis - 1 if true_hypothesis > 0 else -1
    periods = 12 if smoke else 60
    deployed = _rollout_inventory(
        environment,
        true_mechanism,
        true_gain,
        predicted_mechanism,
        estimated_gain,
        seed,
        periods,
        parameters["demand_stress"],
    )
    oracle = _rollout_inventory(
        environment,
        true_mechanism,
        true_gain,
        true_mechanism,
        true_gain,
        seed,
        periods,
        parameters["demand_stress"],
    )
    return {
        "deployed_return": deployed.pop("return"),
        "oracle_return": oracle["return"],
        **deployed,
    }


DEFINITIONS: dict[str, NativeDefinition] = {
    "pendulum": NativeDefinition(9, "Gymnasium Pendulum-v1", 3, 0.02, _probe_classic, _evaluate_classic),
    "acrobot": NativeDefinition(9, "Gymnasium Acrobot-v1", 3, 0.02, _probe_classic, _evaluate_classic),
    "inventory_backlog": NativeDefinition(12, "GymInvMgmt Serial backlog", 3, 0.04, _probe_inventory, _evaluate_inventory),
    "inventory_lost_sales": NativeDefinition(12, "GymInvMgmt Serial lost sales", 3, 0.04, _probe_inventory, _evaluate_inventory),
    "supply_network": NativeDefinition(12, "GymInvMgmt MultiEchelon", 6, 0.05, _probe_inventory, _evaluate_inventory),
    "n1_cartpole_allocation": NativeDefinition(
        101,
        "Gymnasium CartPole-v1 directional-actuator drift",
        3,
        0.02,
        _probe_cartpole,
        _evaluate_cartpole,
        probe_costs=(0.01, 0.05),
    ),
    "n6_pendulum": NativeDefinition(
        106,
        "Gymnasium Pendulum-v1 directional-actuator drift",
        3,
        0.02,
        _probe_classic,
        _evaluate_classic,
        probe_costs=(0.01, 0.05),
    ),
}


def _bank_path(
    environment: str,
    gain: float,
    parameters: dict[str, float],
    samples: int,
) -> Path:
    physical_parameters = {
        key: value
        for key, value in parameters.items()
        if key not in {"changed_gain", "severity_scale", "severity_bias"}
    }
    stress = hashlib.sha1(
        json.dumps(physical_parameters, sort_keys=True).encode(),
        usedforsecurity=False,
    ).hexdigest()[:10]
    return (
        NATIVE_ROOT
        / environment
        / f"gain_{gain:.3f}_{stress}_v{NATIVE_PROBE_VERSIONS.get(environment, 1)}_n{samples}.npz"
    )


def _load_or_collect_bank(
    environment: str,
    gain: float,
    parameters: dict[str, float],
    samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    definition = DEFINITIONS[environment]
    path = _bank_path(environment, gain, parameters, samples)
    if path.exists():
        payload = np.load(path)
        nominal = np.asarray(payload["nominal"], dtype=np.float64)
        changed = np.asarray(payload["changed"], dtype=np.float64)
        version = int(np.asarray(payload.get("protocol_version", [0]))[0])
        if (
            nominal.shape == (definition.mechanisms - 1, samples)
            and version == PROTOCOL_VERSION
        ):
            print(f"[native-data:{environment}] reuse {path}")
            return nominal, changed
    print(f"[native-data:{environment}] collect via {definition.benchmark} -> {path}")
    nominal = np.zeros((definition.mechanisms - 1, samples), dtype=np.float64)
    changed = np.zeros_like(nominal)
    for position, mechanism in enumerate(range(1, definition.mechanisms)):
        for sample in range(samples):
            sample_seed = 810_013 + 10_007 * position + sample
            nominal[position, sample] = definition.probe(
                environment,
                mechanism,
                1.0,
                sample_seed,
                parameters,
            )
            changed[position, sample] = definition.probe(
                environment,
                mechanism,
                gain,
                sample_seed,
                parameters,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        nominal=nominal,
        changed=changed,
        benchmark=np.asarray([definition.benchmark]),
        protocol_version=np.asarray([PROTOCOL_VERSION]),
    )
    return nominal, changed


def _histogram_probabilities(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(
        np.searchsorted(edges, values, side="right"),
        minlength=BIN_COUNT,
    ).astype(np.float64)
    counts += 0.5
    return counts / counts.sum()


def _build_problem(
    environment: str,
    parameters: dict[str, float],
    samples: int,
    *,
    change_probabilities: np.ndarray | None = None,
    task_probabilities: np.ndarray | None = None,
    task_severities: np.ndarray | None = None,
) -> tuple[
    DormantBranchProblem,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    definition = DEFINITIONS[environment]
    probe_costs = _probe_costs(definition)
    if environment in DIRECTIONAL_NATIVE_ENVIRONMENTS:
        probe_costs = np.asarray(
            [parameters["right_probe_cost"], parameters["left_probe_cost"]],
            dtype=np.float64,
        )
    nominal, calibration = _load_or_collect_bank(
        environment,
        CALIBRATION_GAIN,
        parameters,
        samples,
    )
    _, online_changed = _load_or_collect_bank(
        environment,
        parameters["changed_gain"],
        parameters,
        samples,
    )
    pooled = np.concatenate((nominal.reshape(-1), calibration.reshape(-1)))
    edges = np.quantile(pooled, np.linspace(0.0, 1.0, BIN_COUNT + 1)[1:-1])
    if np.unique(edges).size < edges.size:
        edges = np.linspace(float(pooled.min()) - 1.0e-9, float(pooled.max()) + 1.0e-9, BIN_COUNT + 1)[1:-1]
    probes: list[ProbeCandidate] = []
    channel = np.zeros(
        (definition.mechanisms - 1, definition.mechanisms + 1, BIN_COUNT),
        dtype=np.float64,
    )
    for position, mechanism in enumerate(range(1, definition.mechanisms)):
        nominal_probability = _histogram_probabilities(nominal[position], edges)
        changed_probability = _histogram_probabilities(calibration[position], edges)
        probes.append(
            ProbeCandidate(
                index=position,
                mechanism=mechanism,
                length=1,
                cost=float(probe_costs[position]),
                nominal_probabilities=tuple(nominal_probability),
                changed_probabilities=tuple(changed_probability),
            )
        )
        channel[position] = np.tile(
            nominal_probability,
            (definition.mechanisms + 1, 1),
        )
        channel[position, mechanism + 1] = changed_probability
    if change_probabilities is None:
        change_probabilities = np.zeros(definition.mechanisms)
        change_probabilities[1:] = 1.0 / (definition.mechanisms - 1)
    else:
        change_probabilities = np.asarray(change_probabilities, dtype=np.float64)
    if task_probabilities is None:
        task_probabilities = change_probabilities.copy()
    if task_severities is None:
        task_severities = np.where(task_probabilities > 0.0, 1.0, 0.0)
    problem = DormantBranchProblem(
        num_mechanisms=definition.mechanisms,
        current_mechanism=0,
        change_probabilities=change_probabilities,
        task_probabilities=task_probabilities,
        task_severities=task_severities,
        no_change_probability=float(parameters["no_change_probability"]),
        probes=tuple(probes),
        decision_thresholds=np.full(definition.mechanisms, 0.5),
        passive_positive_if_nominal=0.03,
        passive_positive_if_changed=0.80,
        change_episode_min=int(parameters["change_episode_min"]),
        change_episode_max=int(parameters["change_episode_max"]),
        reveal_episode_min=int(parameters["reveal_episode_min"]),
        reveal_episode_max=int(parameters["reveal_episode_max"]),
        minimum_reveal_gap=int(parameters["minimum_reveal_gap"]),
        probe_hypothesis_probabilities=channel,
        changed_gain=CALIBRATION_GAIN,
        gain_coordinate_scales=np.full(
            definition.mechanisms,
            float(parameters["coordinate_scale"]),
        ),
    )
    problem.validate()
    return problem, edges, nominal, calibration, online_changed


def _classic_task_profile(setting: Setting, definition: NativeDefinition) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.zeros(definition.mechanisms, dtype=np.float64)
    severities = np.zeros(definition.mechanisms, dtype=np.float64)
    candidates = tuple(range(1, definition.mechanisms))
    if setting.slug.startswith("critical_"):
        # The tail directional task is infrequent but has a materially larger
        # downstream cost, making task-aware diagnosis identifiable.
        probabilities[candidates[0]] = 0.20
        probabilities[candidates[-1]] = 0.80
        severities[candidates[0]] = 1.0
        severities[candidates[-1]] = 4.0
    else:
        probabilities[list(candidates)] = 1.0 / len(candidates)
        severities[list(candidates)] = 1.0
    return probabilities, severities


def _cartpole_directional_profile(
    parameters: dict[str, float],
    definition: NativeDefinition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Risk profile for the two dormant CartPole action channels.

    The future task may need more rightward or leftward corrective impulse.  A
    high criticality on the left channel can therefore rationally outweigh a
    cheaper and cleaner rightward probe, giving distinct acquisition principles
    a real trade-off.
    """
    if definition.mechanisms != 3:
        raise ValueError("Directional CartPole requires current + two action channels.")
    masses = np.asarray(
        [parameters["right_task_mass"], parameters["left_task_mass"]],
        dtype=np.float64,
    )
    if np.any(masses <= 0.0):
        raise ValueError("Directional task masses must be positive.")
    masses /= masses.sum()
    task_probabilities = np.asarray([0.0, *masses], dtype=np.float64)
    task_severities = np.asarray(
        [0.0, parameters["right_task_severity"], parameters["left_task_severity"]],
        dtype=np.float64,
    )
    # Match fault prevalence to the declared future-task mass so the deployed
    # objective, sampling distribution, and Bayes-risk acquisition agree.
    change_probabilities = task_probabilities.copy()
    return change_probabilities, task_probabilities, task_severities


def _certificate_ready(state: RecoveryState, mechanism: int) -> bool:
    gain_mean, gain_second = state.gain_moments()
    correction = gain_mean[mechanism] / max(gain_second[mechanism], 1.0e-8)
    support = state.fault_gain_support
    fault_probability = float(state.fault_probabilities[mechanism])
    returns = np.concatenate(
        (
            [math.exp(-4.0 * (correction - 1.0) ** 2)],
            np.exp(-4.0 * np.square(support * correction - 1.0)),
        )
    )
    probabilities = np.concatenate(
        (
            [1.0 - fault_probability],
            fault_probability * state.conditional_gain_probabilities[mechanism],
        )
    )
    _, lower_bound = weighted_return_lower_bound(
        returns,
        probabilities,
        CERTIFICATE_ALPHA,
    )
    return bool(lower_bound >= MINIMUM_RETURN)


def _sample_hypothesis(
    problem: DormantBranchProblem,
    rng: np.random.Generator,
) -> int:
    if rng.random() < problem.no_change_probability:
        return 0
    mechanism = int(rng.choice(problem.num_mechanisms, p=problem.change_probabilities))
    return mechanism + 1


def _native_summary_metrics(
    experiment: int,
    direct: dict[str, float],
    *,
    coverage: float,
    probe_count: int,
    probe_cost: float,
) -> dict[str, float]:
    metrics = dict(direct)
    safe = 1.0
    if experiment == 12:
        safe = float(direct["fill_rate"] >= 0.95)
        metrics.update(
            {
                "test_order_cost": 25.0 * probe_count,
                "sla_safe_coverage": coverage * safe,
                "false_ready_contract": coverage * (1.0 - safe),
            }
        )
    return metrics


SUMMARY_MAP = {
    "location_brier": "location_brier_mean",
    "localization_correct": "localization_accuracy",
    "severity_absolute_error": "severity_crps_mean",
    "safe_readiness_coverage": "safe_readiness_coverage_mean",
    "unsafe_ready": "unsafe_ready_rate",
    "probe_efficiency": "probe_efficiency_mean",
    "success": "success_rate",
    "episode_length": "episode_length_mean",
    "control_effort": "control_effort_mean",
    "otif": "otif_rate",
    "fill_rate": "fill_rate_mean",
    "shortage_cvar95": "shortage_cvar95",
    "stockout_duration": "stockout_duration_mean",
    "bullwhip_ratio": "bullwhip_ratio_mean",
    "inventory_writeoff": "inventory_writeoff_mean",
    "working_capital": "working_capital_mean",
    "test_order_cost": "test_order_cost_mean",
    "sla_safe_coverage": "sla_safe_coverage_mean",
    "false_ready_contract": "false_ready_contract_rate",
    # exp_N1: directional CartPole.
    "survival_steps": "survival_steps_mean",
    "balanced_500": "balanced_500_rate",
    "pole_angle_rmse": "pole_angle_rmse_mean",
    "cart_excursion_cvar90": "cart_excursion_cvar90",
    "right_duty_cycle": "right_duty_cycle_mean",
    "impulse_imbalance": "impulse_imbalance_mean",
    "stability_regret": "stability_regret_mean",
}


def _evaluate_job(
    spec: ExperimentSpec,
    environment: str,
    setting: Setting,
    method: str,
    seed: int,
    trials: int,
    output: Path,
    smoke: bool,
) -> dict[str, Any]:
    parameters = _setting_parameters(setting)
    definition = DEFINITIONS[environment]
    bank_samples = 4 if smoke else 16
    change_probabilities: np.ndarray | None = None
    task_probabilities: np.ndarray | None = None
    task_severities: np.ndarray | None = None
    if spec.number == 9:
        task_probabilities, task_severities = _classic_task_profile(setting, definition)
    if environment in DIRECTIONAL_NATIVE_ENVIRONMENTS:
        (
            change_probabilities,
            task_probabilities,
            task_severities,
        ) = _cartpole_directional_profile(parameters, definition)
    problem, edges, nominal_bank, calibration_bank, changed_bank = _build_problem(
        environment,
        parameters,
        bank_samples,
        change_probabilities=change_probabilities,
        task_probabilities=task_probabilities,
        task_severities=task_severities,
    )
    monitor_cfg = _monitor_config(method)
    rows: list[dict[str, float]] = []
    true_gain = parameters["changed_gain"]

    for trial in range(trials):
        rng = np.random.default_rng(seed * 1_000_003 + trial)
        true_hypothesis = _sample_hypothesis(problem, rng)
        changed_mechanism = true_hypothesis - 1
        change_episode = int(
            rng.integers(problem.change_episode_min, problem.change_episode_max + 1)
        )
        reveal_episode = int(
            rng.integers(problem.reveal_episode_min, problem.reveal_episode_max + 1)
        )
        monitor_seed = seed * 100_003 + trial
        monitor = build_monitor(monitor_cfg, problem, monitor_seed)
        first_detection: int | None = None
        false_alarm = False
        probe_count = 0
        interaction_cost = 0.0

        for episode in range(reveal_episode):
            active_hypothesis = true_hypothesis if episode >= change_episode else 0
            monitor.begin_episode(episode, active_hypothesis)
            passive = ProbeObservation(
                episode=episode,
                mechanism=0,
                outcome=int(rng.random() < 0.03),
                cost=0.0,
                kind="passive",
            )
            monitor.observe(passive)
            # The directional CartPole protocol models a dormant fault whose
            # earliest onset is public.  A pulse before that point cannot
            # distinguish the healthy system from a fault and otherwise makes
            # every score tie at episode zero (all Bayesian beliefs begin at
            # the no-change state).  Start the common acquisition window at
            # the earliest admissible drift time for every method.
            directional_cartpole = environment in DIRECTIONAL_NATIVE_ENVIRONMENTS
            selected = (
                monitor.select_probe(episode)
                if not directional_cartpole
                or episode >= problem.change_episode_min
                else None
            )
            if selected is not None:
                candidate = problem.probes[selected]
                bank = (
                    changed_bank
                    if active_hypothesis == candidate.mechanism + 1
                    else nominal_bank
                )
                raw = float(bank[selected, rng.integers(bank.shape[1])])
                nominal_mean = float(np.mean(nominal_bank[selected]))
                changed_mean = float(np.mean(calibration_bank[selected]))
                denominator = max(changed_mean - nominal_mean, 1.0e-9)
                coordinate = (raw - nominal_mean) / denominator
                outcome = int(np.searchsorted(edges, raw, side="right"))
                observation = ProbeObservation(
                    episode=episode,
                    mechanism=candidate.mechanism,
                    outcome=outcome,
                    cost=candidate.cost,
                    kind="probe",
                    probe_index=selected,
                    continuous_value=(
                        parameters["severity_scale"] * coordinate
                        + parameters["severity_bias"]
                    ),
                )
                monitor.observe(observation)
                probe_count += 1
                interaction_cost += candidate.cost
            probabilities = monitor.changed_probabilities()
            alarm = bool(np.any(probabilities > ALERT_THRESHOLD))
            false_alarm = false_alarm or (episode < change_episode and alarm)
            if (
                changed_mechanism >= 0
                and episode >= change_episode
                and first_detection is None
                and probabilities[changed_mechanism] > ALERT_THRESHOLD
            ):
                first_detection = episode

        belief = monitor.hypothesis_probabilities()
        support = RecoveryState.gain_support(
            GAIN_MIN,
            GAIN_MAX,
            GAIN_GRID_SIZE,
            CALIBRATION_GAIN,
        )
        state = RecoveryState.from_stage1(
            belief,
            problem.num_mechanisms,
            problem.current_mechanism,
            GAIN_MIN,
            GAIN_MAX,
            GAIN_GRID_SIZE,
            CALIBRATION_GAIN,
            conditional_gain_probabilities=monitor.stage2_gain_prior(support),
        )
        recovery_count = 0
        if np.any(monitor.changed_probabilities() > ALERT_THRESHOLD):
            for step in range(int(parameters["stage2_budget"])):
                gain_mean, gain_second = state.gain_moments()
                variance = np.maximum(0.0, gain_second - np.square(gain_mean))
                mechanisms = np.asarray([probe.mechanism for probe in problem.probes])
                context = RecoverySelectionContext(
                    information_value=variance[mechanisms],
                    task_information_value=variance[mechanisms]
                    * problem.task_probabilities[mechanisms],
                    control_risk=variance[mechanisms] * problem.future_weights[mechanisms],
                    costs=np.asarray([probe.cost for probe in problem.probes]),
                )
                selected = monitor.select_recovery_probe(context, step)
                if selected is None:
                    continue
                raw = float(
                    (
                        changed_bank
                        if true_hypothesis == mechanisms[selected] + 1
                        else nominal_bank
                    )[selected, rng.integers(bank_samples)]
                )
                nominal_mean = float(np.mean(nominal_bank[selected]))
                calibration_mean = float(np.mean(calibration_bank[selected]))
                coordinate = (raw - nominal_mean) / max(
                    calibration_mean - nominal_mean,
                    1.0e-9,
                )
                observed_gain = float(
                    np.clip(1.0 - coordinate * (1.0 - CALIBRATION_GAIN), GAIN_MIN, GAIN_MAX)
                )
                _gain_observation_update(state, int(mechanisms[selected]), observed_gain, 0.08)
                recovery_count += 1
                interaction_cost += float(problem.probes[selected].cost)

        task_metrics = _evaluate_tasks(problem, state, true_hypothesis, true_gain)
        predicted_hypothesis = int(np.argmax(belief))
        predicted_mechanism = predicted_hypothesis - 1 if predicted_hypothesis > 0 else -1
        gain_mean, _ = state.gain_moments()
        estimated_gain = (
            float(gain_mean[predicted_mechanism])
            if predicted_mechanism >= 0
            else 1.0
        )
        # Native deployment must respect the readiness decision.  Otherwise a
        # noisy argmax triggers inverse-gain control even when the certificate
        # prescribes the nominal fallback.
        if spec.number == 9 and (
            predicted_mechanism < 0
            or belief[predicted_hypothesis] < ALERT_THRESHOLD
            or not _certificate_ready(state, predicted_mechanism)
        ):
            predicted_mechanism = -1
            estimated_gain = 1.0
        direct = definition.evaluate(
            environment,
            true_hypothesis,
            true_gain,
            predicted_mechanism,
            estimated_gain,
            seed * 10_003 + trial,
            parameters,
            smoke,
        )
        target = np.zeros(problem.num_mechanisms + 1)
        target[true_hypothesis] = 1.0
        location_brier = float(np.square(belief - target).sum())
        localization_correct = float(predicted_hypothesis == true_hypothesis)
        severity_error = (
            abs(float(gain_mean[changed_mechanism]) - true_gain)
            if changed_mechanism >= 0
            else 0.0
        )
        coverage = float(task_metrics["stage2_readiness_coverage"])
        accepted = max(float(task_metrics["stage2_accepted_task_mass"]), 1.0e-12)
        violation = float(task_metrics["stage2_certificate_violation_mass"]) / accepted
        common = {
            "location_brier": location_brier,
            "localization_correct": localization_correct,
            "severity_absolute_error": severity_error,
            "safe_readiness_coverage": coverage * float(violation <= 0.10),
            "unsafe_ready": coverage * float(violation > 0.10),
            "probe_efficiency": localization_correct / max(probe_count + recovery_count, 1),
        }
        domain = _native_summary_metrics(
            spec.number,
            direct,
            coverage=coverage,
            probe_count=probe_count,
            probe_cost=definition.probe_cost,
        )
        deployed = float(direct["deployed_return"])
        oracle = float(direct["oracle_return"])
        rows.append(
            {
                "trial": float(trial),
                "has_change": float(true_hypothesis > 0),
                "probe_count": float(probe_count),
                "stage2_probe_count": float(recovery_count),
                "interaction_cost": interaction_cost,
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
                    float(false_alarm) if true_hypothesis == 0 else float("nan")
                ),
                **task_metrics,
                "overall_regret": max(0.0, oracle - deployed),
                "changed_task_deployed_return": deployed,
                **common,
                **domain,
            }
        )

    accepted_mass = sum(row["stage2_accepted_task_mass"] for row in rows)
    violations = sum(row["stage2_certificate_violation_mass"] for row in rows)
    summary: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "evaluator_version": EVALUATOR_VERSIONS.get(spec.number, 1),
        "experiment_id": spec.experiment_id,
        "experiment_title": spec.title,
        "experiment_setting": setting.slug,
        "experiment_setting_label": setting.label,
        "environment": environment,
        "monitor": method,
        "baseline_family": str(monitor_cfg.family),
        "seed": seed,
        "trials": trials,
        "backend": "native_benchmark",
        "benchmark": definition.benchmark,
        "native_transition_api": "reset/step",
        "overall_regret_mean": _finite_mean(rows, "overall_regret"),
        "changed_task_deployed_return_mean": _finite_mean(
            rows,
            "changed_task_deployed_return",
        ),
        "stage2_changed_gain_error_after_mean": _finite_mean(
            rows,
            "stage2_changed_gain_error_after",
        ),
        "detected_before_reveal_mean": _finite_mean(rows, "detected_before_reveal"),
        "detection_delay_mean": _finite_mean(rows, "detection_delay"),
        "no_change_false_alarm_mean": _finite_mean(rows, "no_change_false_alarm"),
        "overall_interaction_cost_mean": _finite_mean(rows, "interaction_cost"),
        "stage2_certificate_violation_rate": (
            violations / accepted_mass if accepted_mass > 0.0 else float("nan")
        ),
        "config": {
            "mechanisms": problem.num_mechanisms,
            "stage2_budget": int(parameters["stage2_budget"]),
            "response_bank_samples": bank_samples,
            **parameters,
            "task_probabilities": problem.task_probabilities.tolist(),
            "task_severities": problem.task_severities.tolist(),
        },
    }
    for row_key, summary_key in SUMMARY_MAP.items():
        if any(row_key in row for row in rows):
            summary[summary_key] = _finite_mean(rows, row_key)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trials.csv", rows)
    write_json(output / "summary.json", summary)
    return summary


def run_native_suite(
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
    os.environ.setdefault("MPLCONFIGDIR", str(NATIVE_ROOT / "matplotlib"))
    root = REPOSITORY_ROOT / "artifacts" / spec.experiment_id
    trials = 2 if smoke else 30
    failures: list[dict[str, Any]] = []
    completed = 0
    skipped = 0
    for setting in settings:
        for environment in environments:
            definition = DEFINITIONS.get(environment)
            if definition is None or definition.experiment != spec.number:
                raise ValueError(f"{environment} is not registered for {spec.experiment_id}")
            for method in methods:
                for seed in seeds:
                    output = (
                        root
                        / setting.slug
                        / environment
                        / f"{environment}_{method}_seed{seed}"
                    )
                    payload: dict[str, Any] = {
                        "protocol_version": PROTOCOL_VERSION,
                        "experiment_id": spec.experiment_id,
                        "setting": setting.slug,
                        "environment": environment,
                        "method": method,
                        "seed": seed,
                        "trials": trials,
                        "overrides": list(setting.overrides),
                        "benchmark": definition.benchmark,
                    }
                    if spec.number in EVALUATOR_VERSIONS:
                        payload["evaluator_version"] = EVALUATOR_VERSIONS[spec.number]
                    payload["fingerprint"] = _fingerprint(payload)
                    print(
                        f"[{spec.experiment_id}] setting={setting.slug} "
                        f"env={environment} method={method} seed={seed}"
                    )
                    if dry_run:
                        print(output)
                        continue
                    if _completed(output, payload, force):
                        print(f"[skip] {output}")
                        skipped += 1
                        continue
                    try:
                        output.mkdir(parents=True, exist_ok=True)
                        write_json(output / "job.json", payload)
                        _evaluate_job(
                            spec,
                            environment,
                            setting,
                            method,
                            seed,
                            trials,
                            output,
                            smoke,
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
    ranking = write_ranking_report(
        aggregate,
        experiment_id=spec.experiment_id,
        metric=spec.primary_metric,
        mode=spec.primary_mode,
    )
    if failures:
        write_json(root / "failures.json", {"failures": failures})
    print(
        f"{spec.experiment_id} finished: completed={completed}, "
        f"skipped={skipped}, failures={len(failures)}, aggregate={aggregate}, "
        f"ranking={ranking}"
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} jobs failed; see {root / 'failures.json'}"
        )
