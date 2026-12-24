from __future__ import annotations


def build_monitor(cfg, problem, seed: int):
    from src.monitors.factory import build_monitor as _build_monitor

    return _build_monitor(cfg, problem, seed)

__all__ = ["build_monitor"]
