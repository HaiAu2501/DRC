from __future__ import annotations

from typing import Any

import numpy as np

from src.monitors.base import (
    BaseMonitor,
    RecoverySelectionContext,
    categorical_kl,
)
from src.readiness.problem import ProbeObservation


class BanditQCDMonitor(BaseMonitor):
    """Bandit quickest-change detection over diagnostic mechanisms."""

    def __init__(self, cfg, problem, seed: int) -> None:
        super().__init__(cfg, problem, seed)
        self.scores = np.zeros(problem.num_mechanisms, dtype=np.float64)
        self.counts = np.zeros(problem.num_mechanisms, dtype=np.int64)

    def select_probe(self, episode: int) -> int | None:
        if not self.due(episode):
            return None
        untested = [
            position
            for position, candidate in enumerate(self.problem.probes)
            if self.counts[candidate.mechanism] == 0
        ]
        if untested:
            return untested[0]
        priorities = []
        total = int(self.counts.sum())
        for position, candidate in enumerate(self.problem.probes):
            mechanism = candidate.mechanism
            information = categorical_kl(
                candidate.outcome_probabilities(True),
                candidate.outcome_probabilities(False),
            )
            bonus = float(self.cfg.exploration) * np.sqrt(
                np.log(total + 2.0) / (self.counts[mechanism] + 1.0)
            )
            priorities.append(
                (
                    self.scores[mechanism]
                    + bonus * information / max(candidate.cost, 1.0e-8),
                    position,
                )
            )
        return max(priorities)[1]

    def observe(self, observation: ProbeObservation) -> None:
        super().observe(observation)
        if observation.kind != "probe":
            return
        candidate = next(
            probe
            for probe in self.problem.probes
            if probe.mechanism == observation.mechanism
        )
        nominal = candidate.outcome_probabilities(False)
        changed = candidate.outcome_probabilities(True)
        outcome = observation.outcome
        log_likelihood_ratio = np.log(
            changed[outcome] / nominal[outcome]
        )
        mechanism = observation.mechanism
        self.scores[mechanism] = max(
            0.0,
            self.scores[mechanism] + log_likelihood_ratio,
        )
        self.counts[mechanism] += 1

    def changed_probabilities(self) -> np.ndarray:
        return 1.0 / (
            1.0 + np.exp(-(self.scores - float(self.cfg.threshold)))
        )

    def select_recovery_probe(
        self,
        context: RecoverySelectionContext,
        step: int,
    ) -> int | None:
        del step
        probe_scores = np.asarray(
            [
                self.scores[candidate.mechanism]
                for candidate in self.problem.probes
            ]
        )
        counts = np.asarray(
            [
                self.counts[candidate.mechanism]
                for candidate in self.problem.probes
            ]
        )
        exploration = float(self.cfg.exploration) / np.sqrt(counts + 1.0)
        priorities = (
            probe_scores
            + exploration * context.information_value
        ) / np.maximum(context.costs, 1.0e-8)
        return int(np.argmax(priorities))

    def decisions(self) -> np.ndarray:
        return (self.scores >= float(self.cfg.threshold)).astype(np.int64)

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics["max_cusum"] = float(self.scores.max())
        diagnostics["tested_mechanisms"] = int(np.sum(self.counts > 0))
        return diagnostics
