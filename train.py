from __future__ import annotations

import json

import hydra
from omegaconf import DictConfig

from src.training import train_world_model


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(json.dumps(train_world_model(cfg), indent=2))


if __name__ == "__main__":
    main()
