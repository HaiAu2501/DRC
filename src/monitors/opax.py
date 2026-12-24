import numpy as np

from src.monitors.base import BayesianMonitor, RecoverySelectionContext


class OPAXMonitor(BayesianMonitor):
    """Task-agnostic information-gain probing (OPAX)."""

    def select_probe(self, episode: int) -> int | None:
        if not self.due(episode):
            return None
        cost_power = float(self.cfg.cost_power)
        scores = [
            self.mutual_information(candidate)
            / max(candidate.cost, 1.0e-8) ** cost_power
            for candidate in self.problem.probes
        ]
        return int(max(range(len(scores)), key=scores.__getitem__))

    def select_recovery_probe(
        self,
        context: RecoverySelectionContext,
        step: int,
    ) -> int | None:
        del step
        scores = context.information_value / np.maximum(
            context.costs,
            1.0e-8,
        ) ** float(self.cfg.cost_power)
        return int(np.argmax(scores))
