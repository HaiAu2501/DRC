"""Synthetic plants with a genuine dormant actuator, from four domains.

Each family is a discrete-time state-space system in which a nominal operating
policy drives one effector and leaves the others at zero command, so scaling a
dormant effector cannot change the current-task trajectory.  Every family
asserts that premise numerically rather than assuming it.

The four domains were chosen because loss of actuator effectiveness is a real,
documented failure mode in each, and because their dynamics differ in character
rather than only in parameters:

``attitude``
    Over-actuated attitude control with redundant effectors.  Fast, lightly
    damped, near-linear.  Loss of effectiveness is the standard fault model of
    the fault detection and isolation literature.
``thermal``
    Multi-zone building with variable-air-volume dampers.  Slow, heavily
    damped, strongly disturbed by ambient temperature.  A damper serving an
    unoccupied zone is dormant until that zone is scheduled.  Damper and coil
    faults are the classic subject of building fault detection.
``hydraulic``
    Pump and tank network with a standby pump.  Outflow follows a square-root
    head law, so the response is genuinely nonlinear and saturates when a tank
    empties.  Impeller wear reduces pump effectiveness.
``battery``
    Parallel battery strings feeding a load.  A string that carries little
    current at low demand is dormant; increased internal resistance only shows
    under load, and the terminal response is state-of-charge dependent.

Faults are always multiplicative loss of effectiveness ``g`` on one effector,
which keeps the fault family identical across domains and therefore keeps the
comparison between methods fair.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


CALIBRATION_GAIN = 0.35


@dataclass(frozen=True)
class PlantFamily:
    """One synthetic domain under the shared dormant-actuator protocol."""

    name: str
    label: str
    state_dim: int
    effectors: int
    horizon: int
    current_effector: int
    pulse_amplitude: float
    process_noise: float
    measurement_noise: float
    # Domain-specific shaping of the delivered effort and of the state update.
    deadband: float = 0.0
    saturation: float = 0.0
    leak: float = 0.85
    disturbance: float = 0.0
    square_root_outflow: bool = False
    state_dependent_gain: bool = False
    quadratic_effort: bool = False
    seed: int = 0
    metadata: dict = field(default_factory=dict)

    @property
    def dormant(self) -> tuple[int, ...]:
        return tuple(
            effector
            for effector in range(self.effectors)
            if effector != self.current_effector
        )


FAMILIES: dict[str, PlantFamily] = {
    "attitude": PlantFamily(
        name="attitude",
        label="Over-actuated attitude control",
        state_dim=6,
        effectors=4,
        horizon=12,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.02,
        measurement_noise=0.02,
        leak=0.85,
        seed=20_240_517,
    ),
    "thermal": PlantFamily(
        name="thermal",
        label="Multi-zone VAV building",
        state_dim=5,
        effectors=4,
        horizon=24,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.05,
        measurement_noise=0.05,
        # Thermal mass integrates slowly and ambient conditions drift.
        leak=0.97,
        disturbance=0.05,
        # A VAV box has a minimum damper position: below it the box delivers
        # no air at all, so severe faults stop being distinguishable.
        deadband=0.30,
        seed=61_803,
    ),
    "hydraulic": PlantFamily(
        name="hydraulic",
        label="Pump and tank network",
        state_dim=4,
        effectors=4,
        horizon=16,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.03,
        measurement_noise=0.03,
        leak=0.90,
        square_root_outflow=True,
        # A centrifugal pump must overcome the check-valve cracking pressure
        # before any flow leaves the impeller.
        deadband=0.25,
        seed=31_415,
    ),
    "battery": PlantFamily(
        name="battery",
        label="Parallel battery strings",
        state_dim=4,
        effectors=4,
        horizon=16,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.02,
        measurement_noise=0.03,
        leak=0.93,
        state_dependent_gain=True,
        saturation=0.5,
        seed=27_182,
    ),
    # ------------------------------------------------------------------
    # Compact standard plants, spanning the axis the mechanism analysis
    # identified as decisive: how linear the delivered effort is in actuator
    # effectiveness, and how much observation noise masks the response.
    # ------------------------------------------------------------------
    "reaction_wheel": PlantFamily(
        name="reaction_wheel",
        label="Satellite reaction-wheel array",
        state_dim=6,
        effectors=4,
        horizon=14,
        current_effector=0,
        pulse_amplitude=1.0,
        # Wheel torque is linear in current and spacecraft rate sensors are
        # precise, so this is the most favourable regime for transport.
        process_noise=0.01,
        measurement_noise=0.01,
        leak=0.92,
        seed=99_991,
    ),
    "aircraft_pitch": PlantFamily(
        name="aircraft_pitch",
        label="Aircraft short-period with redundant surfaces",
        state_dim=4,
        effectors=4,
        horizon=12,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.03,
        measurement_noise=0.03,
        leak=0.88,
        seed=17_389,
    ),
    "wood_berry": PlantFamily(
        name="wood_berry",
        label="Wood-Berry distillation column",
        state_dim=4,
        effectors=4,
        horizon=20,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.04,
        measurement_noise=0.04,
        # Composition loops are slow and strongly coupled but nearly linear in
        # the manipulated flows.
        leak=0.95,
        seed=44_497,
    ),
    "dc_servo": PlantFamily(
        name="dc_servo",
        label="Dual-drive gantry servo",
        state_dim=4,
        effectors=4,
        horizon=12,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.02,
        measurement_noise=0.02,
        leak=0.86,
        # Coulomb friction gives a small but real deadband.
        deadband=0.08,
        seed=86_243,
    ),
    "quad_tank": PlantFamily(
        name="quad_tank",
        label="Quadruple-tank process",
        state_dim=4,
        effectors=4,
        horizon=18,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.03,
        measurement_noise=0.03,
        leak=0.93,
        square_root_outflow=True,
        seed=13_121,
    ),
    "quadrotor": PlantFamily(
        name="quadrotor",
        label="Quadrotor attitude with quadratic thrust",
        state_dim=6,
        effectors=4,
        horizon=12,
        current_effector=0,
        pulse_amplitude=1.0,
        process_noise=0.02,
        measurement_noise=0.02,
        leak=0.85,
        quadratic_effort=True,
        seed=52_711,
    ),
    "wind_pitch": PlantFamily(
        name="wind_pitch",
        label="Wind-turbine blade pitch under turbulence",
        state_dim=4,
        effectors=4,
        horizon=16,
        current_effector=0,
        pulse_amplitude=1.0,
        # Turbulent inflow is the dominant disturbance and masks the response.
        process_noise=0.16,
        measurement_noise=0.16,
        leak=0.90,
        disturbance=0.10,
        seed=74_207,
    ),
}


def _transition(family: PlantFamily) -> np.ndarray:
    generator = np.random.default_rng(family.seed)
    matrix = generator.normal(0.0, 0.35, (family.state_dim, family.state_dim))
    matrix = 0.5 * (matrix + matrix.T)
    spectral = max(float(np.abs(np.linalg.eigvalsh(matrix)).max()), 1.0e-9)
    return family.leak * matrix / spectral


def _input_matrix(family: PlantFamily) -> np.ndarray:
    columns = np.zeros((family.state_dim, family.effectors), dtype=np.float64)
    for effector in range(family.effectors):
        columns[effector % family.state_dim, effector] = 1.0
    if family.name == "thermal":
        # A damper mostly heats its own zone and slightly bleeds into the next.
        for effector in range(family.effectors):
            neighbour = (effector + 1) % family.state_dim
            columns[neighbour, effector] += 0.25
    if family.name == "hydraulic":
        # A pump fills its tank and the shared header sees every pump.
        columns[-1, :] += 0.30
    return columns


def _deliver(
    family: PlantFamily,
    gains: np.ndarray,
    command: np.ndarray,
    state: np.ndarray,
) -> np.ndarray:
    effort = gains * command
    if family.deadband > 0.0:
        threshold = family.deadband * family.pulse_amplitude
        effort = np.sign(effort) * np.maximum(np.abs(effort) - threshold, 0.0)
    if family.saturation > 0.0:
        limit = family.pulse_amplitude / family.saturation
        effort = limit * np.tanh(effort / limit)
    if family.quadratic_effort:
        # Rotor thrust grows with the square of angular rate, so effectiveness
        # enters the delivered force quadratically rather than linearly.
        effort = np.sign(effort) * np.square(effort)
    if family.state_dependent_gain:
        # Deliverable current falls as the pack discharges.
        charge = float(np.clip(1.0 - 0.35 * np.mean(np.abs(state)), 0.3, 1.0))
        effort = effort * charge
    return effort


def simulate(
    family: PlantFamily,
    gains: np.ndarray,
    commands: np.ndarray,
    rng: np.random.Generator | None,
    *,
    mismatch: float = 0.0,
) -> np.ndarray:
    """Roll out one trajectory; ``mismatch`` perturbs the predictor's model."""
    transition = _transition(family)
    if mismatch > 0.0:
        perturbation = np.random.default_rng(family.seed + 7).normal(
            0.0,
            1.0,
            transition.shape,
        )
        transition = transition + mismatch * 0.5 * (perturbation + perturbation.T)
    columns = _input_matrix(family)
    state = np.zeros(family.state_dim, dtype=np.float64)
    observations = [state.copy()]
    for index, command in enumerate(commands):
        effort = _deliver(family, gains, command, state)
        state = transition @ state + columns @ effort
        if family.square_root_outflow:
            # Torricelli outflow: drainage grows with the square root of head.
            state = state - 0.10 * np.sign(state) * np.sqrt(np.abs(state))
        if family.disturbance > 0.0:
            state = state + family.disturbance * np.sin(0.4 * index)
        if rng is not None:
            state = state + rng.normal(0.0, family.process_noise, family.state_dim)
        measurement = state.copy()
        if rng is not None:
            measurement = measurement + rng.normal(
                0.0,
                family.measurement_noise,
                family.state_dim,
            )
        observations.append(measurement)
    return np.asarray(observations, dtype=np.float64)


def pulse_commands(family: PlantFamily, effector: int) -> np.ndarray:
    """Zero-integral diagnostic pulse isolated on one effector."""
    commands = np.zeros((family.horizon, family.effectors), dtype=np.float64)
    half = max(1, family.horizon // 2)
    commands[:half, effector] = family.pulse_amplitude
    commands[half:, effector] = -family.pulse_amplitude
    return commands


def current_task_commands(family: PlantFamily) -> np.ndarray:
    """The nominal operating policy, which excites only the current effector."""
    commands = np.zeros((family.horizon, family.effectors), dtype=np.float64)
    commands[:, family.current_effector] = family.pulse_amplitude
    return commands


def current_invariance(family: PlantFamily, seed: int) -> float:
    """Mean squared current-task difference across a dormant fault.

    The dormancy premise requires this to be zero: the operating policy never
    commands the dormant effector, so scaling it cannot be observed.
    """
    commands = current_task_commands(family)
    healthy = np.ones(family.effectors, dtype=np.float64)
    faulty = healthy.copy()
    faulty[family.dormant[0]] = CALIBRATION_GAIN
    left = simulate(family, healthy, commands, np.random.default_rng(seed))
    right = simulate(family, faulty, commands, np.random.default_rng(seed))
    return float(np.mean(np.square(left - right)))
