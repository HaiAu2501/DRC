"""Measure how faithfully the transported coordinate tracks true effectiveness.

The normalized coordinate is

    z_tilde = (z_q - m_0) / (m_1 - m_0),

whose ideal value under the linear signature model is

    ideal(g) = (1 - g) / (1 - g_0).

The coordinate is anchored at two points only: the nominal rollout (g = 1,
z_tilde = 0) and the single calibrated fault (g = g_0, z_tilde = 1). Every other
severity is an unverified linear assumption. This script measures the realized
coordinate on a dense grid of true gains and reports the transport calibration
error, split into the interpolation interval [g_0, 1] and the extrapolation
region below g_0.

Run with no arguments; results land in artifacts/analysis/transport_calibration/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.experiments.cross_physics import (
    BACKENDS,
    _actions,
    _make_env,
    _rollout,
)
from src.experiments.monitoring_common import CALIBRATION_GAIN
from src.mujoco_readiness.scoring import matched_signature_coordinate
from utils.io import write_csv, write_json


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPOSITORY_ROOT / "artifacts" / "analysis" / "transport_calibration"
ENVIRONMENTS = ("bipedal_walker", "bipedal_walker_hardcore")
GAIN_GRID = tuple(round(0.15 + 0.05 * step, 2) for step in range(17))


def ideal_coordinate(gain: float) -> float:
    return (1.0 - gain) / (1.0 - CALIBRATION_GAIN)


def measure(environment: str, episodes: int) -> list[dict[str, float]]:
    """Collect the noiseless matched coordinate over the true-gain grid."""
    definition = BACKENDS[environment]
    env = _make_env(definition)
    records: list[dict[str, float]] = []
    try:
        for mechanism in definition.candidates:
            actions = _actions(definition, mechanism)
            nominal_gains = np.ones(definition.action_dim, dtype=np.float32)
            calibration_gains = nominal_gains.copy()
            calibration_gains[mechanism] = CALIBRATION_GAIN
            for episode in range(episodes):
                seed = 640_000 + episode
                nominal = _rollout(
                    env,
                    definition,
                    seed,
                    actions,
                    nominal_gains,
                )
                calibrated = _rollout(
                    env,
                    definition,
                    seed,
                    actions,
                    calibration_gains,
                )
                for gain in GAIN_GRID:
                    gains = nominal_gains.copy()
                    gains[mechanism] = gain
                    actual = _rollout(env, definition, seed, actions, gains)
                    records.append(
                        {
                            "environment": environment,
                            "mechanism": float(mechanism),
                            "episode": float(episode),
                            "true_gain": float(gain),
                            "coordinate": float(
                                matched_signature_coordinate(
                                    actual,
                                    nominal,
                                    calibrated,
                                )
                            ),
                            "ideal": ideal_coordinate(gain),
                        }
                    )
    finally:
        env.close()
    return records


def summarize(records: list[dict[str, float]]) -> dict:
    curve: list[dict[str, float]] = []
    for environment in ENVIRONMENTS:
        for gain in GAIN_GRID:
            values = np.asarray(
                [
                    record["coordinate"]
                    for record in records
                    if record["environment"] == environment
                    and record["true_gain"] == gain
                ],
                dtype=np.float64,
            )
            if not len(values):
                continue
            curve.append(
                {
                    "environment": environment,
                    "true_gain": gain,
                    "ideal": ideal_coordinate(gain),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "bias": float(values.mean() - ideal_coordinate(gain)),
                    "samples": float(len(values)),
                }
            )
    summary: dict = {
        "calibration_gain": CALIBRATION_GAIN,
        "gain_grid": list(GAIN_GRID),
        "note": (
            "The coordinate is anchored only at g=1 and g=g_0. Interpolation "
            "covers [g_0, 1]; extrapolation covers gains below g_0."
        ),
    }
    for environment in ENVIRONMENTS:
        rows = [row for row in curve if row["environment"] == environment]
        if not rows:
            continue
        absolute = np.asarray([abs(row["bias"]) for row in rows])
        interpolation = np.asarray(
            [
                abs(row["bias"])
                for row in rows
                if row["true_gain"] >= CALIBRATION_GAIN
            ]
        )
        extrapolation = np.asarray(
            [
                abs(row["bias"])
                for row in rows
                if row["true_gain"] < CALIBRATION_GAIN
            ]
        )
        # Signal-to-noise of the coordinate: how far the mean moves per unit
        # of severity, relative to its own episode-to-episode spread.
        mild = [row for row in rows if row["true_gain"] >= 0.60]
        severe = [row for row in rows if row["true_gain"] <= 0.35]
        summary[environment] = {
            "transport_calibration_error": float(absolute.mean()),
            "interpolation_error": float(interpolation.mean()),
            "extrapolation_error": float(extrapolation.mean()),
            "mild_fault_noise_to_signal": float(
                np.mean([row["std"] for row in mild])
                / max(np.mean([row["ideal"] for row in mild]), 1.0e-9)
            ),
            "severe_fault_noise_to_signal": float(
                np.mean([row["std"] for row in severe])
                / max(np.mean([row["ideal"] for row in severe]), 1.0e-9)
            ),
        }
    summary["curve"] = curve
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    episodes = 4 if arguments.smoke else arguments.episodes

    records: list[dict[str, float]] = []
    for environment in ENVIRONMENTS:
        print(f"[transport-calibration] {environment}: {episodes} episodes")
        records.extend(measure(environment, episodes))
    summary = summarize(records)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "coordinates.csv", records)
    write_csv(OUTPUT / "curve.csv", summary["curve"])
    write_json(OUTPUT / "summary.json", summary)
    for environment in ENVIRONMENTS:
        if environment not in summary:
            continue
        stats = summary[environment]
        print(
            f"{environment}: TCE={stats['transport_calibration_error']:.4f} "
            f"(interp {stats['interpolation_error']:.4f}, "
            f"extrap {stats['extrapolation_error']:.4f}), "
            f"noise/signal mild={stats['mild_fault_noise_to_signal']:.3f} "
            f"severe={stats['severe_fault_noise_to_signal']:.3f}"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
