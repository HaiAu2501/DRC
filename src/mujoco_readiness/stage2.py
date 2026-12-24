from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.mujoco_readiness.simulation import (
    mechanism_sequence,
    normalized_tracking_error,
)
from utils.envs import action_bounds, snapshot_env


@dataclass(frozen=True)
class Stage2Plan:
    """Recovered task-policy family and continuous readiness certificates."""

    hypothesis_probabilities: np.ndarray
    fault_probabilities: np.ndarray
    estimated_gains: np.ndarray
    gain_standard_deviations: np.ndarray
    gain_corrections: np.ndarray
    predicted_return_mean: np.ndarray
    predicted_return_lcb: np.ndarray
    ready: np.ndarray
    model_rollouts: int


@dataclass
class RecoveryState:
    """Joint location-and-effectiveness state handed from Stage 1 to Stage 2.

    Baselines supply a categorical fault belief and receive a broad gain prior.
    Methods that already infer effectiveness in Stage 1 may supply that
    conditional gain posterior directly; Stage 2 then continues updating it
    from physical recovery trajectories.
    """

    hypothesis_probabilities: np.ndarray
    fault_gain_support: np.ndarray
    conditional_gain_probabilities: np.ndarray
    observation_counts: np.ndarray

    @staticmethod
    def gain_support(
        gain_min: float,
        gain_max: float,
        gain_grid_size: int,
        calibrated_gain: float,
    ) -> np.ndarray:
        support = np.linspace(
            float(gain_min),
            float(gain_max),
            int(gain_grid_size),
            dtype=np.float64,
        )
        return np.unique(np.append(support, float(calibrated_gain)))

    @classmethod
    def from_stage1(
        cls,
        hypothesis_probabilities: np.ndarray,
        action_dim: int,
        current_mechanism: int,
        gain_min: float,
        gain_max: float,
        gain_grid_size: int,
        calibrated_gain: float,
        conditional_gain_probabilities: np.ndarray | None = None,
    ) -> RecoveryState:
        belief = np.asarray(hypothesis_probabilities, dtype=np.float64).copy()
        if belief.shape != (action_dim + 1,):
            raise ValueError(
                "Stage-1 hypothesis belief must have shape "
                f"({action_dim + 1},), got {belief.shape}."
            )
        belief = np.clip(belief, 0.0, None)
        if float(belief.sum()) <= 0.0:
            raise ValueError("Stage-1 hypothesis belief must have positive mass.")
        belief /= belief.sum()
        belief[current_mechanism + 1] = 0.0
        if float(belief.sum()) <= 0.0:
            belief[0] = 1.0
        belief /= belief.sum()

        support = cls.gain_support(
            gain_min,
            gain_max,
            gain_grid_size,
            calibrated_gain,
        )
        if conditional_gain_probabilities is None:
            conditional = np.full(
                (action_dim, len(support)),
                1.0 / len(support),
                dtype=np.float64,
            )
        else:
            conditional = np.clip(
                np.asarray(
                    conditional_gain_probabilities,
                    dtype=np.float64,
                ),
                0.0,
                None,
            )
            if conditional.shape != (action_dim, len(support)):
                raise ValueError(
                    "Stage-1 gain prior must have shape "
                    f"({action_dim}, {len(support)}), got {conditional.shape}."
                )
            row_sums = conditional.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0.0):
                raise ValueError("Every Stage-1 gain-prior row must have positive mass.")
            conditional /= row_sums
        return cls(
            hypothesis_probabilities=belief,
            fault_gain_support=support,
            conditional_gain_probabilities=conditional,
            observation_counts=np.zeros(action_dim, dtype=np.int64),
        )

    @property
    def fault_probabilities(self) -> np.ndarray:
        return self.hypothesis_probabilities[1:].copy()

    def gain_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Return marginal first and second moments of actuator gains."""
        fault_probability = self.fault_probabilities
        conditional_mean = (
            self.conditional_gain_probabilities @ self.fault_gain_support
        )
        conditional_second = (
            self.conditional_gain_probabilities
            @ np.square(self.fault_gain_support)
        )
        mean = (1.0 - fault_probability) + (
            fault_probability * conditional_mean
        )
        second = (1.0 - fault_probability) + (
            fault_probability * conditional_second
        )
        return mean, second

    def gain_variances(self) -> np.ndarray:
        mean, second = self.gain_moments()
        return np.maximum(0.0, second - np.square(mean))

    def update(
        self,
        mechanism: int,
        nominal_error: float,
        fault_errors: np.ndarray,
        relative_temperature: float,
        minimum_temperature: float,
    ) -> None:
        """Fit one local actuator-effectiveness posterior from a trajectory."""
        errors = np.concatenate(
            ([float(nominal_error)], np.asarray(fault_errors, dtype=np.float64))
        )
        errors = np.maximum(errors, 0.0)
        spread = float(np.quantile(errors, 0.75) - errors.min())
        temperature = max(
            float(minimum_temperature),
            float(relative_temperature) * max(spread, 1.0e-12),
        )
        likelihoods = np.exp(
            -0.5 * (errors - errors.min()) / temperature
        )
        likelihoods = np.clip(likelihoods, 1.0e-12, 1.0)
        nominal_likelihood = float(likelihoods[0])
        fault_likelihoods = likelihoods[1:]

        conditional_prior = self.conditional_gain_probabilities[mechanism]
        fault_evidence = float(conditional_prior @ fault_likelihoods)
        hypothesis_likelihoods = np.full(
            len(self.hypothesis_probabilities),
            nominal_likelihood,
            dtype=np.float64,
        )
        hypothesis_likelihoods[mechanism + 1] = fault_evidence
        self.hypothesis_probabilities *= hypothesis_likelihoods
        self.hypothesis_probabilities /= self.hypothesis_probabilities.sum()

        conditional_posterior = conditional_prior * fault_likelihoods
        conditional_posterior /= conditional_posterior.sum()
        self.conditional_gain_probabilities[mechanism] = conditional_posterior
        self.observation_counts[mechanism] += 1


def belief_entropy(probabilities: np.ndarray) -> float:
    values = np.clip(
        np.asarray(probabilities, dtype=np.float64),
        1.0e-12,
        1.0,
    )
    return float(-np.sum(values * np.log(values)))


def recovery_entropy(state: RecoveryState) -> float:
    """Joint entropy of fault location and conditional gain uncertainty."""
    location_entropy = belief_entropy(state.hypothesis_probabilities)
    conditional = np.asarray(
        [
            belief_entropy(row)
            for row in state.conditional_gain_probabilities
        ],
        dtype=np.float64,
    )
    return float(
        location_entropy + state.fault_probabilities @ conditional
    )


def weighted_return_lower_bound(
    returns: np.ndarray,
    probabilities: np.ndarray,
    alpha: float,
) -> tuple[float, float]:
    values = np.clip(np.asarray(returns, dtype=np.float64), 0.0, 1.0)
    weights = np.clip(
        np.asarray(probabilities, dtype=np.float64),
        0.0,
        None,
    )
    if values.shape != weights.shape or values.ndim != 1:
        raise ValueError("Returns and probabilities must be matching vectors.")
    if float(weights.sum()) <= 0.0:
        raise ValueError("Return probabilities must have positive mass.")
    weights /= weights.sum()
    tail_probability = float(np.clip(alpha, 1.0e-6, 1.0 - 1.0e-6))
    mean = float(np.sum(weights * values))
    variance = float(np.sum(weights * np.square(values - mean)))
    radius = np.sqrt(
        variance * (1.0 - tail_probability) / tail_probability
    )
    return mean, float(np.clip(mean - radius, 0.0, 1.0))


def adapt_task_actions(
    nominal_actions: np.ndarray,
    mechanism: int,
    correction: float,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    actions = np.asarray(nominal_actions, dtype=np.float32).copy()
    actions[:, mechanism] *= float(correction)
    return np.clip(actions, low, high)


def build_stage2_plan(
    cfg,
    env,
    predictor,
    problem,
    recovery_state: RecoveryState,
    seed: int,
) -> Stage2Plan:
    """Build policies and certificates from recovered local dynamics."""
    action_dim = problem.num_mechanisms
    belief = recovery_state.hypothesis_probabilities.copy()
    fault_probabilities = recovery_state.fault_probabilities
    gain_means, gain_seconds = recovery_state.gain_moments()
    gain_variances = recovery_state.gain_variances()
    corrections = np.ones(action_dim, dtype=np.float64)
    predicted_means = np.ones(action_dim, dtype=np.float64)
    predicted_lcbs = np.zeros(action_dim, dtype=np.float64)
    ready = np.zeros(action_dim, dtype=bool)
    nominal_gains = np.ones(action_dim, dtype=np.float32)
    low, high = action_bounds(env)
    model_rollouts = 0

    for mechanism in range(action_dim):
        if mechanism == problem.current_mechanism:
            continue
        probability = float(fault_probabilities[mechanism])
        correction = float(
            gain_means[mechanism] / max(gain_seconds[mechanism], 1.0e-8)
        )
        corrections[mechanism] = correction
        observation, _ = env.reset(seed=seed + 800_001 + mechanism)
        snapshot = snapshot_env(env)
        nominal_actions = mechanism_sequence(
            action_dim,
            mechanism,
            int(cfg.mujoco.future_horizon),
            float(cfg.mujoco.future_amplitude),
        )
        adapted_actions = adapt_task_actions(
            nominal_actions,
            mechanism,
            correction,
            low,
            high,
        )
        target_members = predictor.predict_members(
            snapshot,
            observation,
            nominal_actions,
        )
        model_rollouts += 1

        scenario_returns: list[np.ndarray] = []
        scenario_weights: list[float] = []
        healthy_members = predictor.predict_members_with_gains(
            snapshot,
            observation,
            adapted_actions,
            nominal_gains,
        )
        model_rollouts += 1
        scenario_returns.append(
            member_tracking_returns(healthy_members, target_members)
        )
        scenario_weights.append(1.0 - probability)

        for gain, conditional_probability in zip(
            recovery_state.fault_gain_support,
            recovery_state.conditional_gain_probabilities[mechanism],
            strict=True,
        ):
            fault_gains = nominal_gains.copy()
            fault_gains[mechanism] = float(gain)
            fault_members = predictor.predict_members_with_gains(
                snapshot,
                observation,
                adapted_actions,
                fault_gains,
            )
            model_rollouts += 1
            scenario_returns.append(
                member_tracking_returns(fault_members, target_members)
            )
            scenario_weights.append(
                probability * float(conditional_probability)
            )

        member_count = scenario_returns[0].size
        returns = np.concatenate(scenario_returns)
        weights = np.concatenate(
            [
                np.full(member_count, weight / member_count)
                for weight in scenario_weights
            ]
        )
        mean, lower_bound = weighted_return_lower_bound(
            returns,
            weights,
            float(cfg.stage2.certificate_alpha),
        )
        predicted_means[mechanism] = mean
        predicted_lcbs[mechanism] = lower_bound
        ready[mechanism] = (
            lower_bound >= float(cfg.stage2.minimum_return)
        )

    return Stage2Plan(
        hypothesis_probabilities=belief,
        fault_probabilities=fault_probabilities,
        estimated_gains=gain_means,
        gain_standard_deviations=np.sqrt(gain_variances),
        gain_corrections=corrections,
        predicted_return_mean=predicted_means,
        predicted_return_lcb=predicted_lcbs,
        ready=ready,
        model_rollouts=model_rollouts,
    )


def member_tracking_returns(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    return np.asarray(
        [
            np.exp(
                -min(
                    normalized_tracking_error(prediction, target),
                    10.0,
                )
            )
            for prediction, target in zip(
                predictions,
                targets,
                strict=True,
            )
        ],
        dtype=np.float64,
    )
