from __future__ import annotations

from typing import Any

import numpy as np

from src.monitors.base import BayesianMonitor, RecoverySelectionContext
from src.readiness.problem import ProbeCandidate, ProbeObservation


class ASIDFIMMonitor(BayesianMonitor):
    """A-optimal Fisher-information probing (ASID).

    The benchmark exposes a finite library of complete diagnostic trajectories
    and a held-out categorical channel at the healthy and calibrated-fault
    gains.  Inside that shared interface, the method uses the
    secant between those two calibrated channels as the local likelihood
    derivative.  It never receives simulator state, analytic Jacobians, or
    additional calibration trajectories.
    """

    def __init__(self, cfg, problem, seed: int) -> None:
        super().__init__(cfg, problem, seed)
        self._mechanisms = tuple(
            candidate.mechanism for candidate in self.problem.probes
        )
        self._probability_floor = float(
            self.cfg.get("fisher_probability_floor", 1.0e-8)
        )
        self._variance_floor = float(
            self.cfg.get("prior_variance_floor", 1.0e-4)
        )
        self._matrix_regularization = float(
            self.cfg.get("matrix_regularization", 1.0e-10)
        )
        if self._probability_floor <= 0.0:
            raise ValueError("fisher_probability_floor must be positive.")
        if self._variance_floor <= 0.0:
            raise ValueError("prior_variance_floor must be positive.")
        if self._matrix_regularization < 0.0:
            raise ValueError("matrix_regularization must be non-negative.")

        fault_mass = (
            (1.0 - self.problem.no_change_probability)
            * self.problem.change_probabilities
        )
        delta = self._gain_delta
        prior_variances = np.asarray(
            [
                max(
                    self._variance_floor,
                    fault_mass[mechanism]
                    * (1.0 - fault_mass[mechanism])
                    * delta**2,
                )
                for mechanism in self._mechanisms
            ],
            dtype=np.float64,
        )
        self._design_precision = np.diag(1.0 / prior_variances)
        self._fisher_matrices = tuple(
            self._categorical_fisher(candidate)
            for candidate in self.problem.probes
        )
        self._last_a_optimal_score = 0.0

    @property
    def _gain_delta(self) -> float:
        if self.problem.changed_gain is None:
            return 1.0
        return max(1.0e-8, 1.0 - float(self.problem.changed_gain))

    def _design_hypothesis_prior(self) -> np.ndarray:
        prior = np.concatenate(
            (
                [self.problem.no_change_probability],
                (
                    (1.0 - self.problem.no_change_probability)
                    * self.problem.change_probabilities
                ),
            )
        ).astype(np.float64)
        return prior / prior.sum()

    def _categorical_fisher(self, candidate: ProbeCandidate) -> np.ndarray:
        """Return the secant categorical FIM for one matched trajectory."""
        channel = self.problem.probe_channel(candidate)
        nominal = channel[0]
        derivatives = np.stack(
            [
                (channel[mechanism + 1] - nominal) / self._gain_delta
                for mechanism in self._mechanisms
            ],
            axis=1,
        )
        predictive = self._design_hypothesis_prior() @ channel
        inverse_probability = 1.0 / np.maximum(
            predictive,
            self._probability_floor,
        )
        fisher = derivatives.T @ (inverse_probability[:, None] * derivatives)
        return 0.5 * (fisher + fisher.T)

    def _inverse(self, matrix: np.ndarray) -> np.ndarray:
        regularized = np.asarray(matrix, dtype=np.float64) + (
            self._matrix_regularization * np.eye(matrix.shape[0])
        )
        try:
            return np.linalg.inv(regularized)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(regularized)

    def _a_optimal_reduction(
        self,
        precision: np.ndarray,
        fisher: np.ndarray,
    ) -> float:
        covariance_before = self._inverse(precision)
        covariance_after = self._inverse(precision + fisher)
        return max(
            0.0,
            float(np.trace(covariance_before - covariance_after)),
        )

    def select_probe(self, episode: int) -> int | None:
        if not self.due(episode):
            return None
        cost_power = float(self.cfg.cost_power)
        scores = np.asarray(
            [
                self._a_optimal_reduction(
                    self._design_precision,
                    fisher,
                )
                / max(candidate.cost, 1.0e-8) ** cost_power
                for candidate, fisher in zip(
                    self.problem.probes,
                    self._fisher_matrices,
                    strict=True,
                )
            ],
            dtype=np.float64,
        )
        selected = int(np.argmax(scores))
        self._last_a_optimal_score = float(scores[selected])
        return selected

    def select_recovery_probe(
        self,
        context: RecoverySelectionContext,
        step: int,
    ) -> int | None:
        del step
        variances = np.maximum(
            np.asarray(context.information_value, dtype=np.float64),
            self._variance_floor,
        )
        if variances.shape != (len(self.problem.probes),):
            raise ValueError("Recovery variances must match the probe library.")
        precision = np.diag(1.0 / variances)
        scores = np.asarray(
            [
                self._a_optimal_reduction(precision, fisher)
                / max(float(cost), 1.0e-8) ** float(self.cfg.cost_power)
                for fisher, cost in zip(
                    self._fisher_matrices,
                    context.costs,
                    strict=True,
                )
            ],
            dtype=np.float64,
        )
        selected = int(np.argmax(scores))
        self._last_a_optimal_score = float(scores[selected])
        return selected

    def observe(self, observation: ProbeObservation) -> None:
        super().observe(observation)
        if observation.kind != "probe":
            return
        if observation.probe_index is None:
            position = next(
                index
                for index, candidate in enumerate(self.problem.probes)
                if candidate.mechanism == observation.mechanism
            )
        else:
            position = int(observation.probe_index)
        if not 0 <= position < len(self._fisher_matrices):
            raise ValueError(
                f"Probe index {position} is outside the probe library."
            )
        self._design_precision += self._fisher_matrices[position]

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics.update(
            {
                "a_optimal_score": self._last_a_optimal_score,
                "design_precision_trace": float(
                    np.trace(self._design_precision)
                ),
                "fisher_information_trace_max": float(
                    max(np.trace(matrix) for matrix in self._fisher_matrices)
                ),
            }
        )
        return diagnostics
