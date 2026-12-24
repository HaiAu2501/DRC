from __future__ import annotations


def evaluate_mujoco_readiness(cfg):
    # Lazy import keeps reusable simulation utilities independent from the
    # high-level runner and prevents method packages from forming cycles.
    from src.mujoco_readiness.runner import (
        evaluate_mujoco_readiness as _evaluate,
    )

    return _evaluate(cfg)

__all__ = ["evaluate_mujoco_readiness"]
