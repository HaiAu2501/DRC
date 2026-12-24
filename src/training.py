from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import trange

from src.data import TransitionDataset
from src.models import EnsembleWorldModel, save_world_model
from utils.io import write_json
from utils.seed import resolve_device, seed_everything


def _tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float32, device=device)


@torch.no_grad()
def _validation_loss(
    model: EnsembleWorldModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
) -> float:
    losses: list[float] = []
    for member_index in range(model.ensemble_size):
        member_losses: list[float] = []
        for start in range(0, len(states), batch_size):
            stop = start + batch_size
            loss = model.member_nll(
                member_index,
                states[start:stop],
                actions[start:stop],
                targets[start:stop],
            )
            member_losses.append(float(loss))
        losses.append(float(np.mean(member_losses)))
    return float(np.mean(losses))


def train_world_model(cfg: DictConfig) -> dict[str, Any]:
    seed_everything(int(cfg.seed))
    device = resolve_device(str(cfg.device))
    dataset = TransitionDataset.load(cfg.paths.dataset)
    rng = np.random.default_rng(int(cfg.seed))
    permutation = rng.permutation(len(dataset))
    validation_size = max(1, int(len(dataset) * float(cfg.train.validation_fraction)))
    validation_indices = permutation[:validation_size]
    training_indices = permutation[validation_size:]
    if len(training_indices) < int(cfg.train.batch_size):
        raise ValueError("Training dataset is smaller than one batch.")

    states = _tensor(dataset.states, device)
    actions = _tensor(dataset.actions, device)
    targets = _tensor(
        np.concatenate(
            (
                dataset.next_states - dataset.states,
                dataset.rewards[:, None],
            ),
            axis=-1,
        ),
        device,
    )
    training_index_tensor = torch.as_tensor(training_indices, device=device)
    validation_index_tensor = torch.as_tensor(validation_indices, device=device)

    model = EnsembleWorldModel(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        ensemble_size=int(cfg.model.ensemble_size),
        hidden_sizes=list(cfg.model.hidden_sizes),
        min_log_std=float(cfg.model.min_log_std),
        max_log_std=float(cfg.model.max_log_std),
    ).to(device)
    model.set_normalization(
        torch.cat(
            (
                states[training_index_tensor],
                actions[training_index_tensor],
            ),
            dim=-1,
        ),
        targets[training_index_tensor],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.learning_rate),
        weight_decay=float(cfg.train.weight_decay),
    )

    batch_size = int(cfg.train.batch_size)
    batches_per_epoch = math.ceil(len(training_indices) / batch_size)
    best_validation = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in trange(int(cfg.train.epochs), desc="train"):
        model.train()
        epoch_losses: list[float] = []
        for _ in range(batches_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for member_index in range(model.ensemble_size):
                if bool(cfg.train.bootstrap):
                    indices = rng.choice(training_indices, size=batch_size, replace=True)
                else:
                    indices = rng.choice(training_indices, size=batch_size, replace=False)
                index_tensor = torch.as_tensor(indices, device=device)
                losses.append(
                    model.member_nll(
                        member_index,
                        states[index_tensor],
                        actions[index_tensor],
                        targets[index_tensor],
                    )
                )
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))

        model.eval()
        validation_loss = _validation_loss(
            model,
            states[validation_index_tensor],
            actions[validation_index_tensor],
            targets[validation_index_tensor],
            batch_size,
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_nll": float(np.mean(epoch_losses)),
                "validation_nll": validation_loss,
            }
        )
        if validation_loss < best_validation - 1.0e-5:
            best_validation = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= int(cfg.train.patience):
            break

    model.load_state_dict(best_state)
    model.eval()
    extra = {
        "best_validation_nll": best_validation,
        "dataset_size": len(dataset),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "history": history,
    }
    save_world_model(model, cfg.paths.checkpoint, extra=extra)
    log_path = Path(cfg.paths.checkpoint).with_suffix(".train.json")
    write_json(log_path, extra)
    return {
        "checkpoint": str(cfg.paths.checkpoint),
        "device": str(device),
        "best_validation_nll": best_validation,
        "epochs": len(history),
    }
