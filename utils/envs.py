from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from omegaconf import DictConfig, OmegaConf


@dataclass
class EnvSnapshot:
    kind: str
    state: Any
    elapsed_steps: int | None
    rng_state: dict[str, Any] | None


def make_env(cfg: DictConfig) -> gym.Env:
    kwargs = OmegaConf.to_container(cfg.kwargs, resolve=True) if "kwargs" in cfg else {}
    return gym.make(cfg.id, **kwargs)


def flat_observation(observation: np.ndarray) -> np.ndarray:
    return np.asarray(observation, dtype=np.float32).reshape(-1)


def action_bounds(env: gym.Env) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(env.action_space, gym.spaces.Box):
        raise TypeError("Only continuous Box action spaces are supported.")
    return (
        np.asarray(env.action_space.low, dtype=np.float32).reshape(-1),
        np.asarray(env.action_space.high, dtype=np.float32).reshape(-1),
    )


def snapshot_env(env: gym.Env) -> EnvSnapshot:
    base = env.unwrapped
    elapsed = getattr(env, "_elapsed_steps", None)
    rng_state = None
    if getattr(base, "np_random", None) is not None:
        rng_state = copy.deepcopy(base.np_random.bit_generator.state)

    if hasattr(base, "data") and hasattr(base, "set_state"):
        state = (
            np.array(base.data.qpos, copy=True),
            np.array(base.data.qvel, copy=True),
        )
        return EnvSnapshot("mujoco", state, elapsed, rng_state)
    if hasattr(base, "state"):
        return EnvSnapshot("state", copy.deepcopy(base.state), elapsed, rng_state)
    raise TypeError(f"Environment {type(base).__name__} does not support state snapshots.")


def restore_env(env: gym.Env, snapshot: EnvSnapshot) -> None:
    base = env.unwrapped
    if snapshot.kind == "mujoco":
        qpos, qvel = snapshot.state
        base.set_state(np.array(qpos, copy=True), np.array(qvel, copy=True))
    elif snapshot.kind == "state":
        base.state = copy.deepcopy(snapshot.state)
    else:
        raise ValueError(f"Unknown snapshot kind: {snapshot.kind}")

    if snapshot.elapsed_steps is not None and hasattr(env, "_elapsed_steps"):
        env._elapsed_steps = snapshot.elapsed_steps
    if snapshot.rng_state is not None and getattr(base, "np_random", None) is not None:
        base.np_random.bit_generator.state = copy.deepcopy(snapshot.rng_state)
