from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from tqdm import trange

from utils.envs import action_bounds, flat_observation, make_env
from utils.io import ensure_parent


@dataclass
class TransitionDataset:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminated: np.ndarray

    def __len__(self) -> int:
        return len(self.states)

    @property
    def state_dim(self) -> int:
        return int(self.states.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    def save(self, path: str | Path) -> None:
        destination = ensure_parent(path)
        np.savez_compressed(
            destination,
            states=self.states,
            actions=self.actions,
            rewards=self.rewards,
            next_states=self.next_states,
            terminated=self.terminated,
        )

    @classmethod
    def load(cls, path: str | Path) -> "TransitionDataset":
        with np.load(path) as payload:
            return cls(
                states=payload["states"].astype(np.float32),
                actions=payload["actions"].astype(np.float32),
                rewards=payload["rewards"].astype(np.float32),
                next_states=payload["next_states"].astype(np.float32),
                terminated=payload["terminated"].astype(np.float32),
            )


def collect_transitions(cfg: DictConfig) -> TransitionDataset:
    env = make_env(cfg.env)
    observation, _ = env.reset(seed=int(cfg.seed))
    env.action_space.seed(int(cfg.seed))
    low, high = action_bounds(env)
    center = (high + low) / 2.0
    scale = (high - low) / 2.0
    rng = np.random.default_rng(int(cfg.seed))
    colored = np.zeros_like(center)
    correlation = float(cfg.data.noise_correlation)

    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    rewards: list[float] = []
    next_states: list[np.ndarray] = []
    terminated_flags: list[float] = []

    for _ in trange(int(cfg.data.num_steps), desc="collect"):
        if cfg.data.policy == "random":
            action = np.asarray(env.action_space.sample(), dtype=np.float32)
        elif cfg.data.policy == "colored_noise":
            innovation = rng.normal(size=center.shape).astype(np.float32)
            colored = correlation * colored + np.sqrt(1.0 - correlation**2) * innovation
            action = np.clip(center + scale * np.tanh(colored), low, high)
        else:
            raise ValueError(f"Unknown data policy: {cfg.data.policy}")

        next_observation, reward, terminated, truncated, _ = env.step(action)
        states.append(flat_observation(observation))
        actions.append(action.reshape(-1))
        rewards.append(float(reward))
        next_states.append(flat_observation(next_observation))
        terminated_flags.append(float(terminated))

        if terminated or truncated:
            observation, _ = env.reset()
            colored.fill(0.0)
        else:
            observation = next_observation

    env.close()
    return TransitionDataset(
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        next_states=np.asarray(next_states, dtype=np.float32),
        terminated=np.asarray(terminated_flags, dtype=np.float32),
    )
