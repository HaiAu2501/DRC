from __future__ import annotations

import numpy as np
import torch

from src.models import EnsembleWorldModel
from src.mujoco_readiness.predictors import LearnedEnsemblePredictor
from utils.envs import EnvSnapshot


def test_world_model_shapes_and_finite_loss() -> None:
    model = EnsembleWorldModel(
        state_dim=3,
        action_dim=1,
        ensemble_size=4,
        hidden_sizes=[16, 16],
    )
    states = torch.randn(32, 3)
    actions = torch.randn(32, 1)
    targets = torch.randn(32, 4)
    model.set_normalization(torch.cat((states, actions), dim=-1), targets)
    loss = model.member_nll(0, states, actions, targets)
    next_states, rewards, reward_std = model.predict_member(0, states, actions)
    assert torch.isfinite(loss)
    assert next_states.shape == (32, 3)
    assert rewards.shape == (32,)
    assert reward_std.shape == (32,)
    assert torch.all(reward_std > 0)


def test_vectorized_prediction_matches_member_loop() -> None:
    torch.manual_seed(3)
    model = EnsembleWorldModel(
        state_dim=3,
        action_dim=2,
        ensemble_size=4,
        hidden_sizes=[16, 16],
    )
    states = torch.randn(4, 11, 3)
    actions = torch.randn(4, 11, 2)
    indices = torch.arange(4)
    vectorized = model.predict_members(indices, states, actions)
    looped = [
        model.predict_member(index, states[index], actions[index])
        for index in range(4)
    ]
    for output_index in range(3):
        expected = torch.stack([item[output_index] for item in looped])
        torch.testing.assert_close(vectorized[output_index], expected)


def test_learned_predictor_exposes_member_trajectories() -> None:
    model = EnsembleWorldModel(
        state_dim=3,
        action_dim=2,
        ensemble_size=4,
        hidden_sizes=[16, 16],
    )
    predictor = LearnedEnsemblePredictor(model)
    snapshot = EnvSnapshot("state", None, None, None)
    initial = np.zeros(3, dtype=np.float32)
    actions = np.zeros((5, 2), dtype=np.float32)
    members = predictor.predict_members(snapshot, initial, actions)
    mean = predictor.predict(snapshot, initial, actions)
    assert members.shape == (4, 6, 3)
    np.testing.assert_allclose(mean, members.mean(axis=0))
