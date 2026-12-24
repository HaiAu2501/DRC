from __future__ import annotations

from abc import ABC, abstractmethod

import gymnasium as gym
import numpy as np
import torch

from src.models import EnsembleWorldModel, load_world_model
from src.mujoco_readiness.simulation import execute_trajectory
from utils.envs import EnvSnapshot, make_env
from utils.seed import resolve_device


class TrajectoryPredictor(ABC):
    @abstractmethod
    def predict(
        self,
        snapshot: EnvSnapshot,
        initial_observation: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        return None

    def predict_members(
        self,
        snapshot: EnvSnapshot,
        initial_observation: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        return self.predict(
            snapshot,
            initial_observation,
            actions,
        )[None, ...]

    def predict_with_gains(
        self,
        snapshot: EnvSnapshot,
        initial_observation: np.ndarray,
        actions: np.ndarray,
        actuator_gains: np.ndarray,
    ) -> np.ndarray:
        """Counterfactual prediction under multiplicative actuator gains.

        The nominal model consumes applied actions. A gain fault is therefore
        represented by scaling the commanded sequence before model rollout.
        """
        return self.predict(
            snapshot,
            initial_observation,
            np.asarray(actions, dtype=np.float32)
            * np.asarray(actuator_gains, dtype=np.float32),
        )

    def predict_members_with_gains(
        self,
        snapshot: EnvSnapshot,
        initial_observation: np.ndarray,
        actions: np.ndarray,
        actuator_gains: np.ndarray,
    ) -> np.ndarray:
        return self.predict_members(
            snapshot,
            initial_observation,
            np.asarray(actions, dtype=np.float32)
            * np.asarray(actuator_gains, dtype=np.float32),
        )

class SimulatorPredictor(TrajectoryPredictor):
    """Exact nominal simulator used only for smoke/oracle protocol checks."""

    def __init__(self, env: gym.Env) -> None:
        self.env = env
        self.env.reset(seed=0)

    def predict(
        self,
        snapshot: EnvSnapshot,
        initial_observation: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        del initial_observation
        gains = np.ones(actions.shape[1], dtype=np.float32)
        return execute_trajectory(
            self.env,
            snapshot,
            actions,
            gains,
        ).observations

    def close(self) -> None:
        self.env.close()


class LearnedEnsemblePredictor(TrajectoryPredictor):
    def __init__(self, model: EnsembleWorldModel) -> None:
        self.model = model
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def predict_members(
        self,
        snapshot: EnvSnapshot,
        initial_observation: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        del snapshot
        member_count = self.model.ensemble_size
        member_indices = torch.arange(member_count, device=self.device)
        state = torch.as_tensor(
            initial_observation,
            dtype=torch.float32,
            device=self.device,
        ).reshape(1, 1, -1).expand(member_count, 1, -1)
        predictions = [state[:, 0]]
        action_tensors = torch.as_tensor(
            np.asarray(actions, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        layers = self.model.inference_layers(range(member_count))
        for action in action_tensors:
            action_tensor = action.reshape(1, 1, -1).expand(
                member_count,
                1,
                -1,
            )
            state, _, _ = self.model.predict_members(
                member_indices,
                state,
                action_tensor,
                layers=layers,
            )
            predictions.append(state[:, 0])
        return (
            torch.stack(predictions, dim=1)
            .float()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

    def predict(
        self,
        snapshot: EnvSnapshot,
        initial_observation: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        return self.predict_members(
            snapshot,
            initial_observation,
            actions,
        ).mean(axis=0)

def build_predictor(cfg) -> TrajectoryPredictor:
    if str(cfg.mujoco.model_source) == "simulator":
        return SimulatorPredictor(make_env(cfg.env))
    if str(cfg.mujoco.model_source) != "checkpoint":
        raise ValueError(f"Unknown model_source: {cfg.mujoco.model_source}")
    device = resolve_device(str(cfg.device))
    amp_dtype = torch.float16 if device.type == "cuda" else None
    model, _ = load_world_model(
        cfg.paths.checkpoint,
        device,
        amp_dtype=amp_dtype,
    )
    return LearnedEnsemblePredictor(model)
