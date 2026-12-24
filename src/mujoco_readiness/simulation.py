from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from utils.envs import EnvSnapshot, flat_observation, restore_env


@dataclass(frozen=True)
class Trajectory:
    observations: np.ndarray
    rewards: np.ndarray
    applied_actions: np.ndarray


def observation_from_env(env: gym.Env) -> np.ndarray:
    base = env.unwrapped
    if hasattr(base, "_get_obs"):
        return flat_observation(base._get_obs())
    raise TypeError(f"{type(base).__name__} does not expose a MuJoCo observation.")


def mechanism_sequence(
    action_dim: int,
    mechanism: int,
    horizon: int,
    amplitude: float,
) -> np.ndarray:
    """Zero-integral pulse that excites exactly one actuator."""
    sequence = np.zeros((horizon, action_dim), dtype=np.float32)
    split = max(1, horizon // 2)
    sequence[:split, mechanism] = amplitude
    sequence[split:, mechanism] = -amplitude
    return sequence


def execute_trajectory(
    env: gym.Env,
    snapshot: EnvSnapshot,
    actions: np.ndarray,
    actuator_gains: np.ndarray,
) -> Trajectory:
    restore_env(env, snapshot)
    observations = [observation_from_env(env)]
    rewards: list[float] = []
    applied_actions: list[np.ndarray] = []
    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)
    try:
        for commanded in np.asarray(actions, dtype=np.float32):
            applied = np.clip(commanded * actuator_gains, low, high)
            observation, reward, terminated, truncated, _ = env.step(applied)
            observations.append(flat_observation(observation))
            rewards.append(float(reward))
            applied_actions.append(applied)
            if terminated or truncated:
                remaining = len(actions) - len(rewards)
                observations.extend([observations[-1].copy()] * remaining)
                rewards.extend([0.0] * remaining)
                applied_actions.extend(
                    [np.zeros_like(applied)] * remaining
                )
                break
    finally:
        restore_env(env, snapshot)
    return Trajectory(
        observations=np.asarray(observations, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        applied_actions=np.asarray(applied_actions, dtype=np.float32),
    )


def prediction_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    if actual.shape != predicted.shape:
        raise ValueError(
            f"Trajectory shape mismatch: actual={actual.shape}, predicted={predicted.shape}"
        )
    return float(np.mean(np.square(actual[1:] - predicted[1:])))


def normalized_tracking_error(
    achieved: np.ndarray,
    target: np.ndarray,
) -> float:
    movement = np.mean(np.square(target[1:] - target[0]))
    mismatch = np.mean(np.square(achieved[1:] - target[1:]))
    return float(mismatch / max(float(movement), 1.0e-10))
