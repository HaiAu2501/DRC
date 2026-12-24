from __future__ import annotations

from omegaconf import DictConfig

from src.monitors.asid import ASIDFIMMonitor
from src.monitors.bandit_qcd import BanditQCDMonitor
from src.monitors.base import BaseMonitor
from src.monitors.bayes_risk import BayesRiskMonitor
from src.monitors.matched_pulse import MatchedPulseMonitor
from src.monitors.opax import OPAXMonitor
from src.monitors.random import RandomProbeMonitor
from src.monitors.sept import SEPTMonitor
from src.monitors.task_oed import TaskOEDMonitor
from src.ours import EvidenceGatedMatchedPulseMonitor
from src.readiness.problem import DormantBranchProblem


MONITORS = {
    "random": RandomProbeMonitor,
    "sept": SEPTMonitor,
    "bandit_qcd": BanditQCDMonitor,
    "opax": OPAXMonitor,
    "asid_fim": ASIDFIMMonitor,
    "bayes_risk": BayesRiskMonitor,
    "task_oed": TaskOEDMonitor,
    "matched_pulse": MatchedPulseMonitor,
    "ours": EvidenceGatedMatchedPulseMonitor,
    # Same class; the disabled evidence gate lives entirely in the config.
    "ours_nogate": EvidenceGatedMatchedPulseMonitor,
}


def build_monitor(
    cfg: DictConfig,
    problem: DormantBranchProblem,
    seed: int,
) -> BaseMonitor:
    try:
        monitor_class = MONITORS[str(cfg.name)]
    except KeyError as error:
        raise ValueError(f"Unknown readiness monitor: {cfg.name}") from error
    return monitor_class(cfg, problem, seed)
