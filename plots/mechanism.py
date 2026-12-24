"""Render the mechanism figure for the synthetic loss-of-effectiveness plant.

Left panel: the fraction of the achievable severity improvement that evidence
transport realizes, as each assumption it relies on is violated.  The dashed
line is the Bayes ceiling for any method restricted to the categorical channel,
which is what the baselines see.

Right panel: how the severity information available in the channel, and that
same categorical ceiling, move as observation noise grows.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "analysis" / "mechanism" / "mechanism.csv"
FIGURES = ROOT / "artifacts" / "figures"

AXES = {
    "deadband": ("Deadband", "#0072B2"),
    "saturation": ("Saturation", "#ff7f0e"),
    "mismatch": ("Model mismatch", "#b22222"),
    "coupling": ("Signature coupling", "#2ca02c"),
}


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT)
    reference = data[data["setting"] == "reference"].iloc[0]
    ceiling = float(reference["bin_only_efficiency"])

    figure, axes = plt.subplots(1, 2, figsize=(3.4, 1.68))

    left = axes[0]
    for column, (label, color) in AXES.items():
        subset = data[data["setting"].str.startswith(column)].copy()
        subset = pd.concat([data[data["setting"] == "reference"], subset])
        subset = subset.sort_values(column)
        left.plot(
            subset[column],
            subset["transport_efficiency"],
            color=color,
            marker="o",
            markersize=2.8,
            linewidth=1.3,
            label=label,
        )
    left.axhline(
        ceiling,
        color="#555555",
        linestyle="--",
        linewidth=0.9,
        zorder=1,
    )
    left.annotate(
        "categorical ceiling",
        xy=(0.30, ceiling),
        xytext=(0.16, ceiling - 0.13),
        fontsize=5.4,
        color="#555555",
    )
    left.set_xlabel("Assumption violation", labelpad=0.6, fontsize=7.1)
    left.set_ylabel("Transport efficiency $\\uparrow$", labelpad=1.2, fontsize=7.1)
    left.set_ylim(0.0, 1.08)
    left.grid(color="#d9d9d9", linewidth=0.55)
    left.spines[["top", "right"]].set_visible(False)
    left.tick_params(axis="both", labelsize=6.1, length=2.0)
    left.legend(fontsize=5.2, frameon=False, loc="lower left")

    right = axes[1]
    noise = data[data["setting"].str.startswith("noise")].sort_values(
        "process_noise"
    )
    right.plot(
        noise["process_noise"],
        noise["information_gap_bits"],
        color="#0072B2",
        marker="o",
        markersize=2.8,
        linewidth=1.5,
        label="Information gap",
    )
    right.set_xlabel("Observation noise", labelpad=0.6, fontsize=7.1)
    right.set_ylabel("Discarded severity\ninformation (bits)", labelpad=1.2,
                     fontsize=7.1)
    right.grid(color="#d9d9d9", linewidth=0.55)
    right.spines[["top"]].set_visible(False)
    right.tick_params(axis="both", labelsize=6.1, length=2.0)

    twin = right.twinx()
    twin.plot(
        noise["process_noise"],
        noise["bin_only_efficiency"],
        color="#ff7f0e",
        marker="s",
        markersize=2.6,
        linewidth=1.2,
        linestyle="--",
    )
    twin.set_ylabel("Categorical ceiling", labelpad=1.6, fontsize=7.1,
                    color="#ff7f0e")
    twin.tick_params(axis="y", labelsize=6.1, length=2.0, colors="#ff7f0e")
    twin.spines[["top"]].set_visible(False)

    figure.tight_layout(pad=0.32, w_pad=1.4)
    figure.savefig(FIGURES / "mechanism_transport.pdf", bbox_inches="tight")
    plt.close(figure)

    print(f"wrote {FIGURES / 'mechanism_transport.pdf'}")


if __name__ == "__main__":
    main()
