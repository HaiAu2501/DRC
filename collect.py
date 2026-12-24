from __future__ import annotations

import hydra
from omegaconf import DictConfig

from src.data import collect_transitions
from utils.seed import seed_everything


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    dataset = collect_transitions(cfg)
    dataset.save(cfg.paths.dataset)
    print(
        f"Saved {len(dataset)} transitions "
        f"(state_dim={dataset.state_dim}, action_dim={dataset.action_dim}) "
        f"to {cfg.paths.dataset}"
    )


if __name__ == "__main__":
    main()
