from __future__ import annotations

import hydra
from omegaconf import DictConfig

from src.mujoco_readiness import evaluate_mujoco_readiness
from utils.reporting import format_mujoco_summary


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    summary = evaluate_mujoco_readiness(cfg)
    print(
        format_mujoco_summary(
            summary,
            cfg.paths.experiment_dir,
        )
    )


if __name__ == "__main__":
    main()
