from src.monitors.base import BayesianMonitor, RecoverySelectionContext


class RandomProbeMonitor(BayesianMonitor):
    def select_probe(self, episode: int) -> int | None:
        if not self.due(episode):
            return None
        return int(self.rng.integers(len(self.problem.probes)))

    def select_recovery_probe(
        self,
        context: RecoverySelectionContext,
        step: int,
    ) -> int | None:
        del step
        return int(self.rng.integers(len(context.costs)))
