from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProbeCandidate:
    """A complete diagnostic trajectory to one mechanism and back."""

    index: int
    mechanism: int
    length: int
    cost: float
    nominal_probabilities: tuple[float, ...]
    changed_probabilities: tuple[float, ...]

    @property
    def outcome_count(self) -> int:
        return len(self.nominal_probabilities)

    def outcome_probabilities(self, changed: bool) -> np.ndarray:
        values = (
            self.changed_probabilities
            if changed
            else self.nominal_probabilities
        )
        return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class ProbeObservation:
    episode: int
    mechanism: int
    outcome: int
    cost: float
    kind: str
    probe_index: int | None = None
    continuous_value: float | None = None


@dataclass(frozen=True)
class DormantBranchProblem:
    num_mechanisms: int
    current_mechanism: int
    change_probabilities: np.ndarray
    task_probabilities: np.ndarray
    task_severities: np.ndarray
    no_change_probability: float
    probes: tuple[ProbeCandidate, ...]
    decision_thresholds: np.ndarray | None
    passive_positive_if_nominal: float
    passive_positive_if_changed: float
    change_episode_min: int
    change_episode_max: int
    reveal_episode_min: int
    reveal_episode_max: int
    minimum_reveal_gap: int
    # Optional general diagnostic channel. Entry [q, h, y] is
    # p(Y_q=y | H=h), where h=0 is nominal and h=j+1 is fault j.
    # Existing one-actuator baselines leave this unset.
    probe_hypothesis_probabilities: np.ndarray | None = None
    # Optional actuator-effectiveness level used to align probe selection with
    # the continuous stage-2 Bayes action.
    changed_gain: float | None = None
    # Optional per-actuator noise scale for a normalized matched-signature
    # coordinate. This refines fault severity without changing the categorical
    # location channel.
    gain_coordinate_scales: np.ndarray | None = None

    def validate(self) -> None:
        if not 0.0 <= self.no_change_probability < 1.0:
            raise ValueError("no_change_probability must be in [0, 1).")
        if self.changed_gain is not None and not 0.0 < self.changed_gain <= 1.0:
            raise ValueError("changed_gain must be in (0, 1].")
        if self.gain_coordinate_scales is not None:
            scales = np.asarray(self.gain_coordinate_scales, dtype=np.float64)
            if scales.shape != (self.num_mechanisms,):
                raise ValueError("gain_coordinate_scales must match num_mechanisms.")
            if np.any(scales <= 0.0):
                raise ValueError("gain_coordinate_scales must be positive.")
        if self.decision_thresholds is not None:
            if self.decision_thresholds.shape != (self.num_mechanisms,):
                raise ValueError(
                    "decision_thresholds must match num_mechanisms."
                )
            if np.any(
                (self.decision_thresholds <= 0.0)
                | (self.decision_thresholds >= 1.0)
            ):
                raise ValueError(
                    "decision_thresholds must be strictly between 0 and 1."
                )
        if self.change_episode_min > self.change_episode_max:
            raise ValueError("Invalid change episode range.")
        if self.reveal_episode_min > self.reveal_episode_max:
            raise ValueError("Invalid reveal episode range.")
        if self.change_episode_max + self.minimum_reveal_gap > self.reveal_episode_max:
            raise ValueError("Some change times cannot satisfy minimum_reveal_gap.")
        if self.probe_hypothesis_probabilities is not None:
            likelihoods = np.asarray(
                self.probe_hypothesis_probabilities,
                dtype=np.float64,
            )
            expected_prefix = (len(self.probes), self.num_mechanisms + 1)
            if likelihoods.ndim != 3 or likelihoods.shape[:2] != expected_prefix:
                raise ValueError(
                    "probe_hypothesis_probabilities must have shape "
                    "(num_probes, num_mechanisms + 1, num_outcomes)."
                )
            if np.any(likelihoods <= 0.0):
                raise ValueError("General probe likelihoods must be positive.")
            if not np.allclose(likelihoods.sum(axis=-1), 1.0):
                raise ValueError("General probe likelihoods must sum to one.")

    @property
    def future_weights(self) -> np.ndarray:
        return self.task_probabilities * self.task_severities

    def readiness_risk(
        self,
        changed_probabilities: np.ndarray,
    ) -> float:
        probabilities = np.clip(
            np.asarray(changed_probabilities, dtype=np.float64),
            0.0,
            1.0,
        )
        if self.changed_gain is None:
            losses = np.minimum(probabilities, 1.0 - probabilities)
        else:
            gain = float(self.changed_gain)
            expected_gain = (1.0 - probabilities) + probabilities * gain
            expected_gain_squared = (
                (1.0 - probabilities) + probabilities * gain**2
            )
            corrections = expected_gain / np.maximum(
                expected_gain_squared,
                1.0e-8,
            )
            losses = (
                (1.0 - probabilities) * np.square(corrections - 1.0)
                + probabilities * np.square(gain * corrections - 1.0)
            )
        return float(np.sum(self.future_weights * losses))

    def change_hazard_at(self, episode: int) -> float:
        """Exact conditional hazard under a uniform change-time schedule."""
        if not self.change_episode_min <= episode <= self.change_episode_max:
            return 0.0
        window = self.change_episode_max - self.change_episode_min + 1
        per_episode_mass = (1.0 - self.no_change_probability) / window
        remaining_times = self.change_episode_max - episode + 1
        survival_mass = (
            self.no_change_probability
            + per_episode_mass * remaining_times
        )
        return float(per_episode_mass / survival_mass)

    def sample_passive_observation(
        self,
        episode: int,
        true_hypothesis: int,
        rng: np.random.Generator,
    ) -> ProbeObservation:
        changed = true_hypothesis == self.current_mechanism + 1
        probability = (
            self.passive_positive_if_changed
            if changed
            else self.passive_positive_if_nominal
        )
        return ProbeObservation(
            episode=episode,
            mechanism=self.current_mechanism,
            outcome=int(rng.random() < probability),
            cost=0.0,
            kind="passive",
        )

    def sample_probe_observation(
        self,
        episode: int,
        candidate: ProbeCandidate,
        true_hypothesis: int,
        rng: np.random.Generator,
    ) -> ProbeObservation:
        probabilities = self.probe_outcome_probabilities(
            candidate,
            true_hypothesis,
        )
        return ProbeObservation(
            episode=episode,
            mechanism=candidate.mechanism,
            outcome=int(
                rng.choice(candidate.outcome_count, p=probabilities)
            ),
            cost=candidate.cost,
            kind="probe",
            probe_index=self.probe_position(candidate),
        )

    def probe_position(self, candidate: ProbeCandidate) -> int:
        return next(
            position
            for position, probe in enumerate(self.probes)
            if probe.mechanism == candidate.mechanism
        )

    def probe_channel(self, candidate: ProbeCandidate) -> np.ndarray:
        if self.probe_hypothesis_probabilities is not None:
            return np.asarray(
                self.probe_hypothesis_probabilities[
                    self.probe_position(candidate)
                ],
                dtype=np.float64,
            )
        nominal = candidate.outcome_probabilities(False)
        changed = candidate.outcome_probabilities(True)
        channel = np.tile(
            nominal,
            (self.num_mechanisms + 1, 1),
        )
        channel[candidate.mechanism + 1] = changed
        return channel

    def probe_outcome_probabilities(
        self,
        candidate: ProbeCandidate,
        true_hypothesis: int,
    ) -> np.ndarray:
        return self.probe_channel(candidate)[true_hypothesis]
