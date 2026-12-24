import numpy as np

from src.monitors.base import (
    BayesianMonitor,
    RecoverySelectionContext,
    categorical_kl,
)


class TaskOEDMonitor(BayesianMonitor):
    """Task-weighted optimal experiment design baseline."""

    def select_probe(self, episode: int) -> int | None:
        if not self.due(episode):
            return None
        probabilities = self.changed_probabilities()
        cost_power = float(self.cfg.cost_power)
        scores = []
        for candidate in self.problem.probes:
            mechanism = candidate.mechanism
            nominal = candidate.outcome_probabilities(False)
            changed = candidate.outcome_probabilities(True)
            symmetric_information = categorical_kl(
                changed,
                nominal,
            ) + categorical_kl(
                nominal,
                changed,
            )
            uncertainty = probabilities[mechanism] * (
                1.0 - probabilities[mechanism]
            )
            scores.append(
                self.problem.future_weights[mechanism]
                * uncertainty
                * symmetric_information
                / max(candidate.cost, 1.0e-8) ** cost_power
            )
        return int(max(range(len(scores)), key=scores.__getitem__))

    def select_recovery_probe(
        self,
        context: RecoverySelectionContext,
        step: int,
    ) -> int | None:
        del step
        scores = context.task_information_value / np.maximum(
            context.costs,
            1.0e-8,
        ) ** float(self.cfg.cost_power)
        return int(np.argmax(scores))
