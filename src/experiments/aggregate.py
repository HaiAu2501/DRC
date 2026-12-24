from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


SUMMARY_METRICS = (
    "overall_regret_mean",
    "selective_future_return_mean",
    "changed_task_deployed_return_mean",
    "stage2_changed_gain_error_after_mean",
    "detected_before_reveal_mean",
    "detection_delay_mean",
    "no_change_false_alarm_mean",
    "stage2_certificate_violation_rate",
    "overall_interaction_cost_mean",
    # Shared readiness and diagnostic metrics.
    "location_brier_mean",
    "localization_accuracy",
    "severity_crps_mean",
    "safe_readiness_coverage_mean",
    "unsafe_ready_rate",
    "probe_efficiency_mean",
    # exp_10, exp_N7, exp_N8: Box2D.
    "gain_posterior_crps_mean",
    "selective_risk_mean",
    "abstention_rate",
    "task_regret_cvar90",
    # exp_09, exp_N6: Classic Control.
    "success_rate",
    "episode_length_mean",
    "control_effort_mean",
    # exp_12: inventory and supply networks.
    "otif_rate",
    "fill_rate_mean",
    "shortage_cvar95",
    "stockout_duration_mean",
    "bullwhip_ratio_mean",
    "inventory_writeoff_mean",
    "working_capital_mean",
    "test_order_cost_mean",
    "sla_safe_coverage_mean",
    "false_ready_contract_rate",
    # exp_N1: directional CartPole.
    "survival_steps_mean",
    "balanced_500_rate",
    "pole_angle_rmse_mean",
    "cart_excursion_cvar90",
    "right_duty_cycle_mean",
    "impulse_imbalance_mean",
    "stability_regret_mean",
)


def aggregate_experiment(
    experiment_id: str,
    root: Path,
    allowed_methods: tuple[str, ...] | None = None,
) -> Path:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("**/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if str(summary.get("experiment_id", experiment_id)) != experiment_id:
            continue
        if (
            allowed_methods is not None
            and str(summary.get("monitor", "")) not in allowed_methods
        ):
            continue
        row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "setting": summary.get("experiment_setting", "baseline"),
            "environment": summary.get("environment", ""),
            "method": summary.get("monitor", ""),
            "seed": summary.get("seed", ""),
            "summary_path": str(path),
        }
        for metric in SUMMARY_METRICS:
            value = summary.get(metric, float("nan"))
            row[metric] = value if isinstance(value, (int, float)) else float("nan")
        rows.append(row)
    destination = root / "aggregate.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        list(rows[0])
        if rows
        else [
            "experiment_id",
            "setting",
            "environment",
            "method",
            "seed",
            "summary_path",
            *SUMMARY_METRICS,
        ]
    )
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    completed = len(rows)
    finite_primary = sum(
        math.isfinite(float(row["overall_regret_mean"]))
        for row in rows
    )
    manifest = {
        "experiment_id": experiment_id,
        "completed_jobs": completed,
        "jobs_with_finite_primary_metric": finite_primary,
        "aggregate_csv": str(destination),
    }
    (root / "aggregate.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return destination


def write_ranking_report(
    aggregate_csv: Path,
    *,
    experiment_id: str,
    metric: str,
    mode: str,
    allowed_methods: tuple[str, ...] | None = None,
) -> Path:
    """Rank methods by their mean over all completed jobs."""
    if mode not in {"min", "max"}:
        raise ValueError(f"Unsupported ranking mode: {mode}")
    values: dict[str, list[float]] = {}
    with aggregate_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            method = str(row["method"])
            if allowed_methods is not None and method not in allowed_methods:
                continue
            try:
                value = float(row[metric])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.setdefault(method, []).append(value)
    means = {
        method: sum(method_values) / len(method_values)
        for method, method_values in values.items()
        if method_values
    }
    ordered = sorted(
        means,
        key=lambda method: means[method],
        reverse=(mode == "max"),
    )
    report = {
        "experiment_id": experiment_id,
        "primary_metric": metric,
        "mode": mode,
        "method_means": means,
        "ranking": ordered,
        "ranked_methods": (
            list(allowed_methods) if allowed_methods is not None else None
        ),
    }
    destination = aggregate_csv.parent / "ranking.json"
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return destination


# Stage 1 of EG-MPT is identical to matched_pulse, so every metric decided
# before the Stage-1/Stage-2 boundary must agree job for job.
STAGE1_IDENTITY_METRICS = (
    "detected_before_reveal_mean",
    "detection_delay_mean",
    "no_change_false_alarm_mean",
    "overall_interaction_cost_mean",
    "location_brier_mean",
    "localization_accuracy",
)

STAGE2_ABLATION_METRICS = (
    "overall_regret_mean",
    "changed_task_deployed_return_mean",
    "stage2_changed_gain_error_after_mean",
    "gain_posterior_crps_mean",
    "safe_readiness_coverage_mean",
    "selective_risk_mean",
    "abstention_rate",
    "task_regret_cvar90",
    "stage2_certificate_violation_rate",
)


def _rows_by_job(aggregate_csv: Path) -> dict[str, dict[tuple[str, ...], dict]]:
    grouped: dict[str, dict[tuple[str, ...], dict]] = {}
    with aggregate_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (
                str(row["setting"]),
                str(row["environment"]),
                str(row["seed"]),
            )
            grouped.setdefault(str(row["method"]), {})[key] = row
    return grouped


def _metric_mean(rows: list[dict], metric: str) -> float:
    values = []
    for row in rows:
        try:
            value = float(row[metric])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return sum(values) / len(values) if values else float("nan")


def write_ablation_report(
    aggregate_csv: Path,
    *,
    experiment_id: str,
    tolerance: float = 1.0e-9,
) -> Path | None:
    """Compare EG-MPT with its two controls, paired job by job.

    ``ours`` versus ``matched_pulse`` checks that Stage-1 metrics are identical
    and measures the contribution of evidence transport. ``ours`` versus
    ``ours_nogate`` measures the contribution of the evidence gate.
    """
    grouped = _rows_by_job(aggregate_csv)
    if "ours" not in grouped:
        return None
    report: dict[str, Any] = {
        "experiment_id": experiment_id,
        "note": (
            "Paired job-for-job comparison. Stage-1 metrics must agree exactly "
            "between ours and matched_pulse; Stage-2 differences are the "
            "measured contribution of evidence transport."
        ),
    }
    for reference in ("matched_pulse", "ours_nogate"):
        if reference not in grouped:
            continue
        shared = sorted(set(grouped["ours"]) & set(grouped[reference]))
        ours_rows = [grouped["ours"][key] for key in shared]
        other_rows = [grouped[reference][key] for key in shared]
        comparison: dict[str, Any] = {"paired_jobs": len(shared)}
        if reference == "matched_pulse":
            deviations = {}
            for metric in STAGE1_IDENTITY_METRICS:
                worst = 0.0
                for ours_row, other_row in zip(ours_rows, other_rows):
                    try:
                        left = float(ours_row[metric])
                        right = float(other_row[metric])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if math.isfinite(left) and math.isfinite(right):
                        worst = max(worst, abs(left - right))
                deviations[metric] = worst
            comparison["stage1_maximum_absolute_deviation"] = deviations
            comparison["stage1_no_regression_holds"] = bool(
                shared
                and all(value <= tolerance for value in deviations.values())
            )
        comparison["stage2_delta"] = {
            metric: _metric_mean(ours_rows, metric)
            - _metric_mean(other_rows, metric)
            for metric in STAGE2_ABLATION_METRICS
        }
        report[f"ours_vs_{reference}"] = comparison
    destination = aggregate_csv.parent / "ablation.json"
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return destination
