import numpy as np

from src.monitors.base import BayesianMonitor, RecoverySelectionContext


class BayesRiskMonitor(BayesianMonitor):
    """Selects the probe with the largest expected Bayes-risk reduction per cost."""

    def select_probe(self, episode: int) -> int | None:
        if not self.due(episode):
            return None
        current_risk = self.estimated_readiness_risk()
        cost_power = float(self.cfg.cost_power)
        scores = [
            (current_risk - self.expected_posterior_risk(candidate))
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
        scores = context.control_risk / np.maximum(
            context.costs,
            1.0e-8,
        ) ** float(self.cfg.cost_power)
        return int(np.argmax(scores))
