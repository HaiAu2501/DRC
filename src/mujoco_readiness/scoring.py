from __future__ import annotations

import numpy as np


def matched_signature_coordinate(
    actual: np.ndarray,
    nominal_prediction: np.ndarray,
    target_prediction: np.ndarray,
) -> float:
    """Least-squares amplitude of the predicted fault signature."""
    residual = np.asarray(actual, dtype=np.float64) - np.asarray(
        nominal_prediction,
        dtype=np.float64,
    )
    signature = np.asarray(target_prediction, dtype=np.float64) - np.asarray(
        nominal_prediction,
        dtype=np.float64,
    )
    residual = residual[1:].reshape(-1)
    signature = signature[1:].reshape(-1)
    squared_norm = float(signature @ signature)
    if squared_norm <= 1.0e-24:
        return 0.0
    return float(residual @ signature / squared_norm)


def matched_signature_score(
    actual: np.ndarray,
    nominal_prediction: np.ndarray,
    target_prediction: np.ndarray,
) -> float:
    """Project a trajectory residual onto a model-predicted fault signature."""
    signature = np.asarray(target_prediction, dtype=np.float64) - np.asarray(
        nominal_prediction,
        dtype=np.float64,
    )
    signature = signature[1:].reshape(-1)
    norm = float(np.linalg.norm(signature))
    if norm <= 1.0e-12:
        return 0.0
    return matched_signature_coordinate(
        actual,
        nominal_prediction,
        target_prediction,
    ) * norm
