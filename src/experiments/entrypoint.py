from __future__ import annotations

from src.experiments import get_experiment, run_experiment


def main(number: int) -> None:
    run_experiment(get_experiment(number))
