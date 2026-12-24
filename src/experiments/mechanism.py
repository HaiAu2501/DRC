"""Over-actuated plant with actuator loss of effectiveness.

This module exists to measure the *internal mechanism* of EG-MPT rather than
its end-to-end score.  On a physics simulator the true generative model is
unknown, so one cannot ask how much of the available severity information a
method actually captures.  Here the model is known in closed form, which makes
three otherwise unmeasurable quantities available:

* the Shannon information about severity that the categorical bin discards;
* the Bayes-optimal severity posterior given the same observation, which upper
  bounds what *any* method could extract from the shared channel;
* the exact conditions under which the linear signature model that transport
  assumes stops holding.

The plant is the standard loss-of-effectiveness fault model from the fault
detection and isolation literature.  A redundant attitude-control system in
trim allocates almost no command to some effectors; those effectors are dormant
and become necessary only when a later
manoeuvre demands them.

Three axes control departures from the assumptions transport relies on:

``saturation``
    Delivered effort is ``u_max * tanh(g * u / u_max)``: a ceiling effect from
    thrust or magnetic saturation, which compresses the *healthy* reference.
``deadband``
    Effort below a threshold delivers nothing, as with static friction or a
    valve or motor deadband.  This is a floor effect, and it is the one that
    makes severe faults mutually indistinguishable, because once ``g * u``
    falls under the threshold, further loss of effectiveness changes nothing.
    It reproduces the plateau measured on the physics backends.
``coupling``
    The dormant effector's input column is rotated towards a shared direction,
    so fault signatures stop being orthogonal.  This degrades localization
    rather than amplitude, and is scored by signature confusability.
``mismatch``
    The nominal predictor uses a perturbed transition matrix, modelling world
    model error rather than a perfect simulator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.mujoco_readiness.scoring import matched_signature_coordinate


CALIBRATION_GAIN = 0.35


@dataclass(frozen=True)
class PlantSpec:
    """Configuration of one over-actuated loss-of-effectiveness plant."""

    # Six states keeps the four effector signatures close to orthogonal in the
    # reference configuration, so the coupling axis has room to degrade them.
    state_dim: int = 6
    effectors: int = 4
    horizon: int = 12
    pulse_amplitude: float = 1.0
    process_noise: float = 0.02
    measurement_noise: float = 0.02
    # Departures from the linear signature model that transport assumes.
    saturation: float = 0.0
    deadband: float = 0.0
    coupling: float = 0.0
    mismatch: float = 0.0
    # The trim allocation drives this effector; every other one is dormant.
    current_effector: int = 0


def _transition(spec: PlantSpec) -> np.ndarray:
    """Stable attitude-like dynamics with mild inter-axis coupling."""
    generator = np.random.default_rng(20_240_517)
    matrix = generator.normal(0.0, 0.35, (spec.state_dim, spec.state_dim))
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    # Rescale into the stable region so trajectories neither blow up nor die.
    return 0.85 * matrix / max(float(np.abs(eigenvalues).max()), 1.0e-9)


def _input_matrix(spec: PlantSpec) -> np.ndarray:
    """Effector columns, optionally rotated towards a shared direction."""
    columns = np.zeros((spec.state_dim, spec.effectors), dtype=np.float64)
    for effector in range(spec.effectors):
        columns[effector % spec.state_dim, effector] = 1.0
    if spec.coupling <= 0.0:
        return columns
    shared = np.ones(spec.state_dim, dtype=np.float64)
    shared /= np.linalg.norm(shared)
    angle = float(np.clip(spec.coupling, 0.0, 1.0)) * (np.pi / 2.0)
    mixed = np.cos(angle) * columns + np.sin(angle) * shared[:, None]
    return mixed / np.maximum(np.linalg.norm(mixed, axis=0, keepdims=True), 1.0e-12)


def _deliver(spec: PlantSpec, gains: np.ndarray, command: np.ndarray) -> np.ndarray:
    """Effort actually delivered by each effector."""
    scaled = gains * command
    if spec.deadband > 0.0:
        threshold = spec.deadband * spec.pulse_amplitude
        scaled = np.sign(scaled) * np.maximum(np.abs(scaled) - threshold, 0.0)
    if spec.saturation > 0.0:
        limit = spec.pulse_amplitude / max(spec.saturation, 1.0e-9)
        scaled = limit * np.tanh(scaled / limit)
    return scaled


def pulse_commands(spec: PlantSpec, effector: int) -> np.ndarray:
    """Zero-integral diagnostic pulse on one effector."""
    commands = np.zeros((spec.horizon, spec.effectors), dtype=np.float64)
    half = max(1, spec.horizon // 2)
    commands[:half, effector] = spec.pulse_amplitude
    commands[half:, effector] = -spec.pulse_amplitude
    return commands


def rollout(
    spec: PlantSpec,
    gains: np.ndarray,
    commands: np.ndarray,
    rng: np.random.Generator | None,
    *,
    predicted: bool = False,
) -> np.ndarray:
    """Simulate one trajectory; ``predicted`` uses the agent's nominal model."""
    transition = _transition(spec)
    if predicted and spec.mismatch > 0.0:
        perturbation = np.random.default_rng(777).normal(
            0.0,
            1.0,
            transition.shape,
        )
        perturbation = 0.5 * (perturbation + perturbation.T)
        transition = transition + spec.mismatch * perturbation
    columns = _input_matrix(spec)
    state = np.zeros(spec.state_dim, dtype=np.float64)
    observations = [state.copy()]
    for command in commands:
        effort = _deliver(spec, gains, command)
        state = transition @ state + columns @ effort
        if rng is not None:
            state = state + rng.normal(0.0, spec.process_noise, spec.state_dim)
        measurement = state.copy()
        if rng is not None:
            measurement = measurement + rng.normal(
                0.0,
                spec.measurement_noise,
                spec.state_dim,
            )
        observations.append(measurement)
    return np.asarray(observations, dtype=np.float64)


def matched_coordinate(
    spec: PlantSpec,
    effector: int,
    true_gain: float,
    rng: np.random.Generator,
) -> float:
    """One realized transported coordinate for a probe on ``effector``.

    The nominal and calibrated references are noiseless model predictions, which
    is what an agent holding a learned nominal model actually has. Only the
    realized rollout carries noise.
    """
    commands = pulse_commands(spec, effector)
    nominal_gains = np.ones(spec.effectors, dtype=np.float64)
    calibrated_gains = nominal_gains.copy()
    calibrated_gains[effector] = CALIBRATION_GAIN
    actual_gains = nominal_gains.copy()
    actual_gains[effector] = true_gain

    nominal = rollout(spec, nominal_gains, commands, None, predicted=True)
    calibrated = rollout(spec, calibrated_gains, commands, None, predicted=True)
    actual = rollout(spec, actual_gains, commands, rng)
    return float(matched_signature_coordinate(actual, nominal, calibrated))


def ideal_coordinate(gain: float) -> float:
    """Value the linear signature model predicts for the coordinate."""
    return (1.0 - gain) / (1.0 - CALIBRATION_GAIN)


def signature_norm(spec: PlantSpec, effector: int) -> float:
    """Euclidean norm of the fault signature, which sets the matched-filter SNR."""
    commands = pulse_commands(spec, effector)
    nominal_gains = np.ones(spec.effectors, dtype=np.float64)
    calibrated_gains = nominal_gains.copy()
    calibrated_gains[effector] = CALIBRATION_GAIN
    nominal = rollout(spec, nominal_gains, commands, None, predicted=True)
    calibrated = rollout(spec, calibrated_gains, commands, None, predicted=True)
    return float(np.linalg.norm((calibrated - nominal)[1:].reshape(-1)))


def signature_confusability(spec: PlantSpec) -> float:
    """Largest cosine similarity between distinct fault signatures.

    Zero means every fault has an orthogonal footprint and localization is
    easy; approaching one means two effectors are indistinguishable from their
    response alone, no matter which method inspects it.
    """
    dormant = [
        effector
        for effector in range(spec.effectors)
        if effector != spec.current_effector
    ]
    signatures = []
    for effector in dormant:
        commands = pulse_commands(spec, effector)
        nominal_gains = np.ones(spec.effectors, dtype=np.float64)
        calibrated_gains = nominal_gains.copy()
        calibrated_gains[effector] = CALIBRATION_GAIN
        nominal = rollout(spec, nominal_gains, commands, None, predicted=True)
        calibrated = rollout(spec, calibrated_gains, commands, None, predicted=True)
        signature = (calibrated - nominal)[1:].reshape(-1)
        signatures.append(signature / max(np.linalg.norm(signature), 1.0e-12))
    worst = 0.0
    for left in range(len(signatures)):
        for right in range(left + 1, len(signatures)):
            worst = max(worst, abs(float(signatures[left] @ signatures[right])))
    return worst


def current_invariance(spec: PlantSpec, rng: np.random.Generator) -> float:
    """Mean squared difference of current-task trajectories across the fault.

    The dormancy premise requires this to be zero up to sampling noise: the
    trim allocation never commands the dormant effector, so scaling it cannot
    change the current-task trajectory.
    """
    commands = np.zeros((spec.horizon, spec.effectors), dtype=np.float64)
    commands[:, spec.current_effector] = spec.pulse_amplitude
    healthy = np.ones(spec.effectors, dtype=np.float64)
    faulty = healthy.copy()
    dormant = (spec.current_effector + 1) % spec.effectors
    faulty[dormant] = CALIBRATION_GAIN
    seed = int(rng.integers(0, 2**31 - 1))
    left = rollout(spec, healthy, commands, np.random.default_rng(seed))
    right = rollout(spec, faulty, commands, np.random.default_rng(seed))
    return float(np.mean(np.square(left - right)))
