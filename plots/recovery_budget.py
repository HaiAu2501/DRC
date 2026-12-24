"""Render the transport-calibration and recovery-budget figures (exp_N8)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "artifacts" / "analysis" / "transport_calibration"
EXPERIMENT = ROOT / "artifacts" / "exp_N8"
FIGURES = ROOT / "artifacts" / "figures"

CALIBRATION_GAIN = 0.35
BUDGETS = (0, 1, 2, 3)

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
ENVIRONMENT_LABELS = {
    "bipedal_walker": "BipedalWalker",
    "bipedal_walker_hardcore": "BipedalWalker Hardcore",
}


def use_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


# ---------------------------------------------------------------------------
# Panel 1: transport calibration
# ---------------------------------------------------------------------------


def draw_calibration(axis: plt.Axes, curve: pd.DataFrame, environment: str,
                     show_legend: bool) -> None:
    subset = curve[curve["environment"] == environment].sort_values("true_gain")
    gains = subset["true_gain"].to_numpy(dtype=float)
    mean = subset["mean"].to_numpy(dtype=float)
    std = subset["std"].to_numpy(dtype=float)
    ideal = subset["ideal"].to_numpy(dtype=float)

    axis.plot(
        gains,
        ideal,
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label="Ideal $(1-g)/(1-g_0)$",
        zorder=3,
    )
    axis.fill_between(
        gains,
        mean - std,
        mean + std,
        color=COLORS[OURS],
        alpha=0.22,
        linewidth=0,
        zorder=2,
    )
    axis.plot(
        gains,
        mean,
        color=COLORS[OURS],
        marker="o",
        markersize=2.6,
        linewidth=1.5,
        label="Realized $\\tilde z$",
        zorder=4,
    )
    axis.axvline(
        CALIBRATION_GAIN,
        color="#b22222",
        linewidth=0.9,
        linestyle=":",
        zorder=1,
    )
    axis.annotate(
        "$g_0$",
        xy=(CALIBRATION_GAIN, axis.get_ylim()[1]),
        xytext=(CALIBRATION_GAIN + 0.015, 1.30),
        color="#b22222",
        fontsize=6.4,
    )
    axis.set_title(ENVIRONMENT_LABELS[environment], fontsize=7.1, pad=2.5)
    axis.set_xlabel("True actuator effectiveness $g$", labelpad=0.6, fontsize=7.1)
    axis.grid(color="#d9d9d9", linewidth=0.55)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="both", labelsize=6.1, length=2.0)
    if show_legend:
        axis.legend(fontsize=5.9, frameon=False, loc="lower left")


def figure_calibration(curve: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(3.4, 1.62), sharey=True)
    for index, environment in enumerate(ENVIRONMENT_LABELS):
        draw_calibration(axes[index], curve, environment, show_legend=index == 0)
    axes[0].set_ylabel("Transported $\\tilde z$", labelpad=1.2, fontsize=7.1)
    figure.tight_layout(pad=0.32, w_pad=0.7)
    figure.savefig(FIGURES / "expN8_transport_calibration.pdf")
    plt.close(figure)


# ---------------------------------------------------------------------------
# Panel 2: recovery budget
# ---------------------------------------------------------------------------


def budget_curve(data: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Macro-average environments and severities first, then seed spread."""
    data = data.copy()
    data["budget"] = (
        data["setting"].str.rsplit("budget", n=1).str[-1].astype(int)
    )
    seed_macro = (
        data.groupby(["budget", "method", "seed"], as_index=False)[metric].mean()
    )
    return (
        seed_macro.groupby(["budget", "method"], as_index=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )


def figure_budget_curves(stats: pd.DataFrame,
                         severity: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(3.4, 1.78))

    left = axes[0]
    for method in METHOD_NAMES:
        curve = stats[stats["method"] == method].sort_values("budget")
        is_ours = method == OURS
        left.plot(
            curve["budget"],
            curve["mean"],
            color=COLORS[method],
            marker="o",
            markersize=2.6 if not is_ours else 3.4,
            linewidth=0.85 if not is_ours else 1.8,
            alpha=0.72 if not is_ours else 1.0,
            label=METHOD_NAMES[method],
            zorder=2 if not is_ours else 4,
        )
    ours = stats[stats["method"] == OURS].sort_values("budget")
    left.errorbar(
        ours["budget"],
        ours["mean"],
        yerr=ours["std"],
        color=COLORS[OURS],
        fmt="none",
        capsize=2.0,
        elinewidth=1.0,
        zorder=5,
    )
    left.set_xticks(list(BUDGETS))
    left.set_xlabel("Stage-2 recovery trajectories", labelpad=0.6, fontsize=7.1)
    left.set_ylabel("Future-task regret $\\downarrow$", labelpad=1.2, fontsize=7.1)
    left.grid(color="#d9d9d9", linewidth=0.55)
    left.spines[["top", "right"]].set_visible(False)
    left.tick_params(axis="both", labelsize=6.1, length=2.0)

    right = axes[1]
    for method in METHOD_NAMES:
        curve = severity[severity["method"] == method].sort_values("budget")
        is_ours = method == OURS
        right.plot(
            curve["budget"],
            curve["mean"],
            color=COLORS[method],
            marker="o",
            markersize=2.6 if not is_ours else 3.4,
            linewidth=0.85 if not is_ours else 1.8,
            alpha=0.72 if not is_ours else 1.0,
            zorder=2 if not is_ours else 4,
        )
    ours_severity = severity[severity["method"] == OURS].sort_values("budget")
    right.errorbar(
        ours_severity["budget"],
        ours_severity["mean"],
        yerr=ours_severity["std"],
        color=COLORS[OURS],
        fmt="none",
        capsize=2.0,
        elinewidth=1.0,
        zorder=5,
    )
    right.set_xticks(list(BUDGETS))
    right.set_xlabel("Stage-2 recovery trajectories", labelpad=0.6, fontsize=7.1)
    right.set_ylabel("Severity CRPS $\\downarrow$", labelpad=1.2, fontsize=7.1)
    right.grid(color="#d9d9d9", linewidth=0.55)
    right.spines[["top", "right"]].set_visible(False)
    right.tick_params(axis="both", labelsize=6.1, length=2.0)
    # Bandit-QCD lies far above the other curves and is clipped by the axis.
    on_scale = severity[severity["method"] != "bandit_qcd"]["mean"]
    right.set_ylim(
        float(on_scale.min()) - 0.006,
        float(on_scale.max()) + 0.010,
    )

    handles, labels = left.get_legend_handles_labels()
    figure.tight_layout(pad=0.32, w_pad=1.1, rect=(0.0, 0.13, 1.0, 1.0))
    figure.legend(
        handles,
        labels,
        fontsize=5.5,
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        columnspacing=1.0,
        handlelength=1.4,
    )
    figure.savefig(
        FIGURES / "expN8_budget_curves.pdf",
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    use_style()
    FIGURES.mkdir(parents=True, exist_ok=True)

    curve = pd.read_csv(CALIBRATION / "curve.csv")
    figure_calibration(curve)

    data = pd.read_csv(EXPERIMENT / "aggregate.csv")
    data = data[data["method"].isin(METHOD_NAMES)]
    stats = budget_curve(data, "overall_regret_mean")
    severity = budget_curve(data, "gain_posterior_crps_mean")
    figure_budget_curves(stats, severity)

    print(f"wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
