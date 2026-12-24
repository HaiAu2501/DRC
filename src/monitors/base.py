from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from omegaconf import DictConfig

from src.readiness.problem import DormantBranchProblem, ProbeCandidate, ProbeObservation


@dataclass(frozen=True)
class RecoverySelectionContext:
    """Method-independent quantities available to a Stage-2 acquisition rule."""

    information_value: np.ndarray
    task_information_value: np.ndarray
    control_risk: np.ndarray
    costs: np.ndarray


def categorical_entropy(probabilities: np.ndarray) -> float:
    probabilities = np.clip(np.asarray(probabilities), 1.0e-12, 1.0)
    return float(-np.sum(probabilities * np.log(probabilities)))


def categorical_kl(left: np.ndarray, right: np.ndarray) -> float:
    left = np.clip(np.asarray(left, dtype=np.float64), 1.0e-12, 1.0)
    right = np.clip(np.asarray(right, dtype=np.float64), 1.0e-12, 1.0)
    return float(np.sum(left * np.log(left / right)))


class BaseMonitor:
    """Common interface for task-readiness monitors.

    A monitor may consume passive residuals and, when permitted, select one
    complete diagnostic trajectory. It never changes the control planner.
    """

    def __init__(
        self,
        cfg: DictConfig,
        problem: DormantBranchProblem,
        seed: int,
    ) -> None:
        self.cfg = cfg
        self.problem = problem
        self.rng = np.random.default_rng(seed)
        self.episode = -1
        self.true_hypothesis = 0
        self.observation_count = 0
        self.probe_observation_count = 0

    @property
    def period(self) -> int:
        return int(self.cfg.get("period", 0))

    def due(self, episode: int) -> bool:
        return self.period > 0 and episode % self.period == 0

    def begin_episode(self, episode: int, true_hypothesis: int) -> None:
        self.episode = int(episode)
        self.true_hypothesis = int(true_hypothesis)

    def select_probe(self, episode: int) -> int | None:
        return None

    def select_recovery_probe(
        self,
        context: RecoverySelectionContext,
        step: int,
    ) -> int | None:
        """Select a local-model recovery experiment.

        Reactive methods have no active Stage-1 probe policy, so their natural
        recovery continuation targets the largest downstream control risk.
        """
        del step
        return int(np.argmax(context.control_risk))

    def observe(self, observation: ProbeObservation) -> None:
        self.observation_count += 1
        if observation.kind == "probe":
            self.probe_observation_count += 1

    def changed_probabilities(self) -> np.ndarray:
        return np.zeros(self.problem.num_mechanisms, dtype=np.float64)

    def hypothesis_probabilities(self) -> np.ndarray:
        """Return the method state as one categorical fault belief.

        Detector-only baselines do not necessarily maintain a normalized
        posterior. Their scores are projected onto the benchmark's one-change
        hypothesis space while retaining the terminal schedule prior when the
        method has collected no fault evidence.
        """
        changed = np.clip(
            np.asarray(self.changed_probabilities(), dtype=np.float64),
            0.0,
            1.0,
        )
        changed[self.problem.current_mechanism] = 0.0
        no_change = float(self.problem.no_change_probability)
        prior = np.concatenate(
            (
                [no_change],
                (1.0 - no_change) * self.problem.change_probabilities,
            )
        )
        if np.allclose(changed, 0.0):
            return prior / prior.sum()
        odds = changed / np.maximum(1.0 - changed, 1.0e-8)
        weights = prior.copy()
        weights[1:] *= np.maximum(odds, 1.0e-8)
        total = float(weights.sum())
        return weights / total if total > 0.0 else prior / prior.sum()

    def stage2_gain_prior(self, gain_support: np.ndarray) -> np.ndarray | None:
        """Return an optional Stage-1 effectiveness posterior for Stage 2."""
        del gain_support
        return None

    def decisions(self) -> np.ndarray:
        threshold = (
            self.problem.decision_thresholds
            if self.problem.decision_thresholds is not None
            else float(self.cfg.get("decision_threshold", 0.5))
        )
        return (
            self.changed_probabilities() >= threshold
        ).astype(np.int64)

    def estimated_readiness_risk(self) -> float:
        return self.problem.readiness_risk(
            self.changed_probabilities()
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "observations": self.observation_count,
            "probe_observations": self.probe_observation_count,
            "max_changed_probability": float(self.changed_probabilities().max()),
        }


class BayesianMonitor(BaseMonitor):
    """Bayesian one-change monitor shared by active diagnostic baselines."""

    def __init__(
        self,
        cfg: DictConfig,
        problem: DormantBranchProblem,
        seed: int,
    ) -> None:
        super().__init__(cfg, problem, seed)
        self.belief = np.zeros(problem.num_mechanisms + 1, dtype=np.float64)
        self.belief[0] = 1.0
        self.use_hazard = bool(cfg.get("use_hazard", True))

    def begin_episode(self, episode: int, true_hypothesis: int) -> None:
        super().begin_episode(episode, true_hypothesis)
        if not self.use_hazard or episode == 0:
            return
        no_change_mass = self.belief[0]
        hazard_mass = (
            self.problem.change_hazard_at(episode) * no_change_mass
        )
        self.belief[0] -= hazard_mass
        self.belief[1:] += hazard_mass * self.problem.change_probabilities
        self.belief /= self.belief.sum()

    def hypothesis_probabilities(self) -> np.ndarray:
        return self.belief.copy()

    def _outcome_likelihoods(
        self,
        mechanism: int,
        nominal: np.ndarray,
        changed: np.ndarray,
        outcome: int,
    ) -> np.ndarray:
        if not 0 <= outcome < len(nominal):
            raise ValueError(
                f"Outcome {outcome} is outside [0, {len(nominal)})."
            )
        likelihoods = np.full_like(self.belief, nominal[outcome])
        likelihoods[mechanism + 1] = changed[outcome]
        return likelihoods

    def posterior_for_outcome(
        self,
        candidate: ProbeCandidate,
        outcome: int,
    ) -> np.ndarray:
        likelihood = self.problem.probe_channel(candidate)[:, outcome]
        posterior = self.belief * likelihood
        return posterior / posterior.sum()

    def outcome_probability(
        self,
        candidate: ProbeCandidate,
        outcome: int,
    ) -> float:
        likelihoods = self.problem.probe_channel(candidate)[:, outcome]
        return float(self.belief @ likelihoods)

    def mutual_information(self, candidate: ProbeCandidate) -> float:
        expected_entropy = sum(
            self.outcome_probability(candidate, outcome)
            * categorical_entropy(
                self.posterior_for_outcome(candidate, outcome)
            )
            for outcome in range(candidate.outcome_count)
        )
        return categorical_entropy(self.belief) - expected_entropy

    def posterior_risk(self, posterior: np.ndarray) -> float:
        return self.problem.readiness_risk(
            posterior[1:]
        )

    def expected_posterior_risk(self, candidate: ProbeCandidate) -> float:
        return float(
            sum(
                self.outcome_probability(candidate, outcome)
                * self.posterior_risk(
                    self.posterior_for_outcome(candidate, outcome)
                )
                for outcome in range(candidate.outcome_count)
            )
        )

    def observe(self, observation: ProbeObservation) -> None:
        super().observe(observation)
        if observation.kind == "passive":
            nominal_positive = self.problem.passive_positive_if_nominal
            changed_positive = self.problem.passive_positive_if_changed
            nominal = np.asarray(
                [1.0 - nominal_positive, nominal_positive],
                dtype=np.float64,
            )
            changed = np.asarray(
                [1.0 - changed_positive, changed_positive],
                dtype=np.float64,
            )
        else:
            candidate = next(
                probe
                for probe in self.problem.probes
                if probe.mechanism == observation.mechanism
            )
            likelihood = self.problem.probe_channel(candidate)[
                :, observation.outcome
            ]
        if observation.kind == "passive":
            likelihood = self._outcome_likelihoods(
                observation.mechanism,
                nominal,
                changed,
                observation.outcome,
            )
        self.belief *= likelihood
        self.belief /= self.belief.sum()

    def changed_probabilities(self) -> np.ndarray:
        return self.belief[1:].copy()

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics.update(
            {
                "belief_entropy": categorical_entropy(self.belief),
                "no_change_probability": float(self.belief[0]),
            }
        )
        return diagnostics
