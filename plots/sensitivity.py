"""Render the one-column, multi-metric robustness figure for Experiment 06."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "exp_06" / "aggregate.csv"
OUTPUT = ROOT / "artifacts" / "figures" / "exp06_sensitivity.pdf"

METHOD_NAMES = {
    "random": "Random",
    "bayes_risk": "Bayes-Risk",
    "bandit_qcd": "Bandit-QCD",
    "sept": "SEPT",
    "asid_fim": "ASID-FIM",
    "opax": "OPAX",
    "task_oed": "Task-OED",
    "ours": "EG-MPT (Ours)",
}
OURS = "ours"
METRICS = (
    ("overall_regret_mean", "Regret $\\downarrow$"),
    ("changed_task_deployed_return_mean", "Return $\\uparrow$"),
    ("stage2_changed_gain_error_after_mean", "Gain MAE $\\downarrow$"),
    ("stage2_certificate_violation_rate", "Cert. violation $\\downarrow$"),
)

COLORS = {
    "random": "#8c8c8c",
    "bayes_risk": "#9467bd",
    "bandit_qcd": "#2ca02c",
    "sept": "#e377c2",
    "asid_fim": "#8c564b",
    "opax": "#ff7f0e",
    "task_oed": "#17becf",
    OURS: "#0072B2",
}


def summarize(
    data: pd.DataFrame,
    settings: list[str],
    metric: str,
) -> pd.DataFrame:
    """Macro-average environments first, then compute seed uncertainty."""
    subset = data[data["setting"].isin(settings)].copy()
    seed_macro = (
        subset.groupby(["setting", "method", "seed"], as_index=False)[metric]
        .mean()
    )
    return (
        seed_macro.groupby(["setting", "method"], as_index=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )


def draw_panel(
    axis: plt.Axes,
    stats: pd.DataFrame,
    settings: list[str],
    labels: list[str],
    metric: str,
    ylabel: str,
    show_x_label: bool,
    column: int,
) -> None:
    pivot_mean = stats.pivot(index="setting", columns="method", values="mean")
    pivot_std = stats.pivot(index="setting", columns="method", values="std")
    pivot_mean = pivot_mean.reindex(settings)
    pivot_std = pivot_std.reindex(settings)
    x = np.arange(len(settings))
    for method in METHOD_NAMES:
        values = pivot_mean[method]
        is_ours = method == OURS
        axis.plot(
            x,
            values,
            color=COLORS[method],
            marker="o",
            markersize=3.0 if not is_ours else 3.8,
            linewidth=0.85 if not is_ours else 1.8,
            alpha=0.72 if not is_ours else 1.0,
            label=METHOD_NAMES[method],
            zorder=2 if not is_ours else 4,
        )
    ours = pivot_mean[OURS]
    ours_std = pivot_std[OURS]
    axis.errorbar(
        x,
        ours,
        yerr=ours_std,
        color=COLORS[OURS],
        fmt="none",
        capsize=2.0,
        elinewidth=1.0,
        zorder=5,
    )
    axis.set_xticks(x, labels)
    if show_x_label:
        axis.set_xlabel(
            "Bins $K$" if len(settings) == 4 else "Episodes $N$",
            labelpad=0.4,
            fontsize=7.1,
        )
    if column == 0:
        # One row label serves both panels; repeating it in the right column
        # wastes the narrow gutter and misaligns it with tick labels.
        axis.set_ylabel(ylabel, labelpad=0, fontsize=7.1)
        axis.yaxis.set_label_coords(-0.20, 0.5)
    axis.grid(axis="y", color="#d9d9d9", linewidth=0.55)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="both", labelsize=6.1, length=2.0)
    values = pivot_mean.to_numpy(dtype=float)
    span = float(values.max() - values.min())
    padding = max(0.015, 0.12 * span)
    axis.set_ylim(float(values.min() - padding), float(values.max() + padding))


def main() -> None:
    data = pd.read_csv(INPUT)
    data = data[data["method"].isin(METHOD_NAMES)]
    bin_settings = ["bins_2", "bins_3", "bins_5", "bins_9"]
    budget_settings = ["calibration_25", "calibration_50", "calibration_200"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(4, 2, figsize=(3.35, 3.95))
    for row, (metric, ylabel) in enumerate(METRICS):
        draw_panel(
            axes[row, 0],
            summarize(data, bin_settings, metric),
            bin_settings,
            ["2", "3", "5", "9"],
            metric,
            ylabel,
            row == len(METRICS) - 1,
            0,
        )
        draw_panel(
            axes[row, 1],
            summarize(data, budget_settings, metric),
            budget_settings,
            ["25", "50", "200"],
            metric,
            ylabel,
            row == len(METRICS) - 1,
            1,
        )
    axes[0, 0].set_title("(a) Categorical bins $K$", fontsize=6.9, fontweight="bold", pad=2)
    axes[0, 1].set_title("(b) Calibration episodes $N$", fontsize=6.9, fontweight="bold", pad=2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=5.65,
        handlelength=1.45,
        columnspacing=0.65,
        bbox_to_anchor=(0.51, 1.01),
    )
    figure.subplots_adjust(left=0.17, right=0.985, top=0.89, bottom=0.075, hspace=0.20, wspace=0.28)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)


if __name__ == "__main__":
    main()
