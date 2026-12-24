from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _number(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{number:.{digits}f}" if np.isfinite(number) else "n/a"


def _percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{100.0 * number:.1f}%" if np.isfinite(number) else "n/a"


def format_mujoco_summary(
    summary: dict[str, Any],
    output_directory: str | Path,
) -> str:
    return "\n".join(
        (
            (
                "MuJoCo readiness "
                f"| env={summary['environment']} "
                f"| monitor={summary['monitor']} "
                f"| seed={summary['seed']} "
                f"| trials={summary['trials']}"
            ),
            (
                "Stage 1 "
                f"| detected={_percent(summary['detected_before_reveal_mean'])} "
                f"| delay={_number(summary['detection_delay_mean'], 2)} "
                f"| false_alarm={_percent(summary['no_change_false_alarm_mean'])} "
                f"| probes={_number(summary['stage1_probe_count_mean'], 2)} "
                f"| cost={_number(summary['stage1_probe_cost_mean'])}"
            ),
            (
                "Stage 2 "
                f"| triggered={_percent(summary['stage2_triggered_mean'])} "
                f"| recovery_traj={_number(summary['stage2_probe_count_mean'], 2)} "
                f"| recovery_H="
                f"{_number(summary.get('stage2_recovery_entropy_before_mean'))}"
                "->"
                f"{_number(summary.get('stage2_recovery_entropy_after_mean'))} "
                f"| gain_err="
                f"{_number(summary.get('stage2_changed_gain_error_before_mean'))}"
                "->"
                f"{_number(summary.get('stage2_changed_gain_error_after_mean'))} "
                f"| coverage={_percent(summary['stage2_readiness_coverage_mean'])} "
                f"| selective_risk={_percent(summary['stage2_selective_risk'])} "
                f"| deployed_return="
                f"{_number(summary.get('changed_task_deployed_return_mean'))} "
                f"| abstain={_percent(summary['changed_task_abstained_mean'])}"
            ),
            (
                "Overall "
                f"| regret={_number(summary['overall_regret_mean'])} "
                f"| interaction_cost={_number(summary['overall_interaction_cost_mean'])} "
                f"| certificate_violations="
                f"{_percent(summary['stage2_certificate_violation_rate'])}"
            ),
            f"Artifacts | {Path(output_directory)}",
        )
    )
