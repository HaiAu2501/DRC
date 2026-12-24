from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from utils.io import ensure_parent


def _mlp(input_dim: int, hidden_sizes: Sequence[int], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = input_dim
    for hidden in hidden_sizes:
        layers.extend((nn.Linear(width, int(hidden)), nn.SiLU()))
        width = int(hidden)
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


class ProbabilisticDynamicsMember(nn.Module):
    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        hidden_sizes: Sequence[int],
        min_log_std: float,
        max_log_std: float,
    ) -> None:
        super().__init__()
        self.network = _mlp(input_dim, hidden_sizes, 2 * target_dim)
        self.target_dim = target_dim
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

    def forward(self, normalized_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw_log_std = self.network(normalized_input).chunk(2, dim=-1)
        # Smoothly constrain variance while retaining gradients near both limits.
        log_std = self.max_log_std - torch.nn.functional.softplus(
            self.max_log_std - raw_log_std
        )
        log_std = self.min_log_std + torch.nn.functional.softplus(
            log_std - self.min_log_std
        )
        return mean, log_std


class EnsembleWorldModel(nn.Module):
    """Bootstrap ensemble predicting normalized (state delta, reward)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        ensemble_size: int,
        hidden_sizes: Sequence[int],
        min_log_std: float = -5.0,
        max_log_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.ensemble_size = int(ensemble_size)
        self.hidden_sizes = tuple(int(x) for x in hidden_sizes)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        input_dim = self.state_dim + self.action_dim
        target_dim = self.state_dim + 1
        self.members = nn.ModuleList(
            [
                ProbabilisticDynamicsMember(
                    input_dim,
                    target_dim,
                    self.hidden_sizes,
                    self.min_log_std,
                    self.max_log_std,
                )
                for _ in range(self.ensemble_size)
            ]
        )
        self.register_buffer("input_mean", torch.zeros(input_dim))
        self.register_buffer("input_std", torch.ones(input_dim))
        self.register_buffer("target_mean", torch.zeros(target_dim))
        self.register_buffer("target_std", torch.ones(target_dim))
        # Evaluation-only stacked parameters. They are intentionally not buffers:
        # checkpoints stay compatible and training state_dicts stay compact.
        self._inference_weights: list[torch.Tensor] | None = None
        self._inference_biases: list[torch.Tensor] | None = None
        self._inference_subset_cache: dict[
            tuple[int, ...], tuple[list[torch.Tensor], list[torch.Tensor]]
        ] = {}
        self.inference_amp_dtype: torch.dtype | None = None

    def set_normalization(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        with torch.no_grad():
            self.input_mean.copy_(inputs.mean(dim=0))
            self.input_std.copy_(inputs.std(dim=0).clamp_min(1.0e-6))
            self.target_mean.copy_(targets.mean(dim=0))
            self.target_std.copy_(targets.std(dim=0).clamp_min(1.0e-6))

    def normalized_batch(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        inputs = torch.cat((states, actions), dim=-1)
        normalized_inputs = (inputs - self.input_mean) / self.input_std
        normalized_targets = None
        if targets is not None:
            normalized_targets = (targets - self.target_mean) / self.target_std
        return normalized_inputs, normalized_targets

    def member_nll(
        self,
        member_index: int,
        states: torch.Tensor,
        actions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        inputs, normalized_targets = self.normalized_batch(states, actions, targets)
        assert normalized_targets is not None
        mean, log_std = self.members[member_index](inputs)
        inverse_variance = torch.exp(-2.0 * log_std)
        return (
            0.5 * (mean - normalized_targets).square() * inverse_variance + log_std
        ).mean()

    def predict_member(
        self,
        member_index: int,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs, _ = self.normalized_batch(states, actions)
        normalized_mean, normalized_log_std = self.members[member_index](inputs)
        mean = normalized_mean * self.target_std + self.target_mean
        std = normalized_log_std.exp() * self.target_std
        next_states = states + mean[..., : self.state_dim]
        rewards = mean[..., self.state_dim]
        reward_std = std[..., self.state_dim]
        return next_states, rewards, reward_std

    def prepare_for_inference(self, amp_dtype: torch.dtype | None = None) -> None:
        """Stack member weights once so all ensemble members run in batched GEMMs.

        The learned parameters and checkpoint format are unchanged. This cache is
        only a vectorized view of the existing ModuleList.
        """
        linear_positions = [
            position
            for position, layer in enumerate(self.members[0].network)
            if isinstance(layer, nn.Linear)
        ]
        self._inference_weights = [
            torch.stack(
                [self.members[index].network[position].weight for index in range(self.ensemble_size)]
            ).detach()
            for position in linear_positions
        ]
        self._inference_biases = [
            torch.stack(
                [self.members[index].network[position].bias for index in range(self.ensemble_size)]
            ).detach()
            for position in linear_positions
        ]
        self._inference_subset_cache.clear()
        self.inference_amp_dtype = amp_dtype

    def inference_layers(
        self,
        member_indices: Sequence[int],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if self._inference_weights is None or self._inference_biases is None:
            self.prepare_for_inference(self.inference_amp_dtype)
        assert self._inference_weights is not None
        assert self._inference_biases is not None
        key = tuple(int(index) for index in member_indices)
        cached = self._inference_subset_cache.get(key)
        if cached is not None:
            return cached
        if key == tuple(range(self.ensemble_size)):
            selected = (self._inference_weights, self._inference_biases)
        else:
            indices = torch.as_tensor(
                key,
                dtype=torch.long,
                device=self._inference_weights[0].device,
            )
            selected = (
                [weights.index_select(0, indices) for weights in self._inference_weights],
                [biases.index_select(0, indices) for biases in self._inference_biases],
            )
        self._inference_subset_cache[key] = selected
        return selected

    def predict_members(
        self,
        member_indices: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        layers: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized prediction.

        Args:
            member_indices: [M] model indices.
            states: [M, B, state_dim].
            actions: [M, B, action_dim].
        """
        if layers is None:
            layers = self.inference_layers(member_indices.tolist())
        weights_by_layer, biases_by_layer = layers
        inputs = torch.cat((states, actions), dim=-1)
        activations = (inputs - self.input_mean) / self.input_std
        for layer_index, (all_weights, all_biases) in enumerate(
            zip(weights_by_layer, biases_by_layer, strict=True)
        ):
            activations = torch.bmm(activations, all_weights.transpose(1, 2))
            activations = activations + all_biases.unsqueeze(1)
            if layer_index + 1 < len(weights_by_layer):
                activations = torch.nn.functional.silu(activations)

        normalized_mean, raw_log_std = activations.chunk(2, dim=-1)
        normalized_log_std = self.max_log_std - torch.nn.functional.softplus(
            self.max_log_std - raw_log_std
        )
        normalized_log_std = self.min_log_std + torch.nn.functional.softplus(
            normalized_log_std - self.min_log_std
        )
        mean = normalized_mean * self.target_std + self.target_mean
        std = normalized_log_std.exp() * self.target_std
        next_states = states + mean[..., : self.state_dim]
        rewards = mean[..., self.state_dim]
        reward_std = std[..., self.state_dim]
        return next_states, rewards, reward_std

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "ensemble_size": self.ensemble_size,
            "hidden_sizes": list(self.hidden_sizes),
            "min_log_std": self.min_log_std,
            "max_log_std": self.max_log_std,
        }


def save_world_model(
    model: EnsembleWorldModel,
    path: str | Path,
    extra: dict[str, Any] | None = None,
) -> None:
    destination = ensure_parent(path)
    torch.save(
        {
            "metadata": model.metadata,
            "state_dict": model.state_dict(),
            "extra": extra or {},
        },
        destination,
    )


def load_world_model(
    path: str | Path,
    device: torch.device | str,
    amp_dtype: torch.dtype | None = None,
) -> tuple[EnsembleWorldModel, dict[str, Any]]:
    payload = torch.load(path, map_location=device)
    model = EnsembleWorldModel(**payload["metadata"])
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    model.prepare_for_inference(amp_dtype)
    return model, payload.get("extra", {})
