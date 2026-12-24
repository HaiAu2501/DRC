from __future__ import annotations

import numpy as np

from src.monitors.matched_pulse import MatchedPulseMonitor
from src.readiness.problem import ProbeObservation


class EvidenceGatedMatchedPulseMonitor(MatchedPulseMonitor):
    """Matched-pulse detection with free transport of severity evidence.

    The categorical location belief and every probe choice are exactly those
    of ``matched_pulse``. A fault-supporting categorical outcome additionally
    opens a conditional channel: the within-bin matched-signature amplitude
    updates actuator effectiveness. That conditional posterior is handed to
    Stage 2, but never feeds back into Stage-1 detection.
    """

    def __init__(self, cfg, problem, seed: int) -> None:
        super().__init__(cfg, problem, seed)
        support = np.linspace(
            float(cfg.gain_min),
            float(cfg.gain_max),
            int(cfg.gain_grid_size),
            dtype=np.float64,
        )
        if problem.changed_gain is not None:
            support = np.unique(np.append(support, float(problem.changed_gain)))
        self.gain_support = support
        self.conditional_gain_probabilities = np.full(
            (problem.num_mechanisms, len(support)),
            1.0 / len(support),
            dtype=np.float64,
        )
        self.severity_update_count = np.zeros(
            problem.num_mechanisms,
            dtype=np.int64,
        )
        self.last_location_log_likelihood_ratio = 0.0

    def observe(self, observation: ProbeObservation) -> None:
        # The location belief is exactly the matched_pulse Bayesian update.
        super().observe(observation)
        if observation.kind != "probe" or observation.continuous_value is None:
            return

        candidate = next(
            probe
            for probe in self.problem.probes
            if probe.mechanism == observation.mechanism
        )
        channel = self.problem.probe_channel(candidate)
        mechanism = candidate.mechanism
        target = float(channel[mechanism + 1, observation.outcome])
        nominal = float(channel[0, observation.outcome])
        log_likelihood_ratio = float(
            np.log(max(target, 1.0e-12) / max(nominal, 1.0e-12))
        )
        self.last_location_log_likelihood_ratio = log_likelihood_ratio
        if log_likelihood_ratio <= float(self.cfg.min_log_likelihood_ratio):
            return

        calibrated_gain = float(self.problem.changed_gain or 0.0)
        expected_coordinate = (
            (1.0 - self.gain_support)
            / max(1.0 - calibrated_gain, 1.0e-8)
        )
        scale = float(self.cfg.coordinate_scale_floor)
        if self.problem.gain_coordinate_scales is not None:
            scale = max(
                scale,
                float(self.problem.gain_coordinate_scales[mechanism]),
            )
        standardized = (
            float(observation.continuous_value) - expected_coordinate
        ) / scale
        log_likelihood = -0.5 * np.square(standardized)
        log_likelihood -= float(log_likelihood.max())
        posterior = (
            self.conditional_gain_probabilities[mechanism]
            * np.exp(log_likelihood)
        )
        posterior /= posterior.sum()
        self.conditional_gain_probabilities[mechanism] = posterior
        self.severity_update_count[mechanism] += 1

    def stage2_gain_prior(self, gain_support: np.ndarray) -> np.ndarray | None:
        target = np.asarray(gain_support, dtype=np.float64)
        prior = np.zeros(
            (self.problem.num_mechanisms, len(target)),
            dtype=np.float64,
        )
        for mechanism in range(self.problem.num_mechanisms):
            prior[mechanism] = np.interp(
                target,
                self.gain_support,
                self.conditional_gain_probabilities[mechanism],
                left=0.0,
                right=0.0,
            )
            if float(prior[mechanism].sum()) <= 0.0:
                prior[mechanism] = 1.0
            prior[mechanism] /= prior[mechanism].sum()
        return prior

    def diagnostics(self) -> dict[str, float | int]:
        diagnostics = super().diagnostics()
        probabilities = np.clip(
            self.conditional_gain_probabilities,
            1.0e-12,
            1.0,
        )
        diagnostics.update(
            {
                "severity_updates": int(self.severity_update_count.sum()),
                "severity_entropy": float(
                    -np.sum(probabilities * np.log(probabilities))
                ),
                "last_location_log_likelihood_ratio": (
                    self.last_location_log_likelihood_ratio
                ),
            }
        )
        return diagnostics
