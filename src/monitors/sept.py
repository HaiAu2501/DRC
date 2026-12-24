from __future__ import annotations

from src.monitors.base import (
    BayesianMonitor,
    RecoverySelectionContext,
    categorical_kl,
)


class SEPTMonitor(BayesianMonitor):
    """Open-loop active system-identification schedule (SEPT).

    The original method plans task-agnostic excitation trajectories. Here each
    complete diagnostic trajectory is ranked once by symmetric information per
    unit task cost; the schedule does not react to observations.
    """

    def __init__(self, cfg, problem, seed: int) -> None:
        super().__init__(cfg, problem, seed)
        scores = []
        for position, candidate in enumerate(problem.probes):
            nominal = candidate.outcome_probabilities(False)
            changed = candidate.outcome_probabilities(True)
            information = categorical_kl(
                changed,
                nominal,
            ) + categorical_kl(
                nominal,
                changed,
            )
            scores.append((information / max(candidate.cost, 1.0e-8), position))
        self.schedule = [position for _, position in sorted(scores, reverse=True)]
        self.schedule_step = 0

    def select_probe(self, episode: int) -> int | None:
        if not self.due(episode):
            return None
        selected = self.schedule[self.schedule_step % len(self.schedule)]
        self.schedule_step += 1
        return selected

    def select_recovery_probe(
        self,
        context: RecoverySelectionContext,
        step: int,
    ) -> int | None:
        del context, step
        selected = self.schedule[self.schedule_step % len(self.schedule)]
        self.schedule_step += 1
        return selected
