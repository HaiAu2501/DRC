"""Measure the internal mechanism of evidence transport, not its score.

Three questions that a physics simulator cannot answer, because there the true
generative model is unknown:

1. *How much severity information does the categorical bin throw away?*
   We estimate ``I(G; C)`` and ``I(G; C, Z)`` on the shared observation
   channel. The gap is a property of the channel alone, identical for every
   method, and it upper bounds what transport could ever recover.

2. *How much of that gap does EG-MPT actually capture?*
   Knowing the model, we can compute the Bayes-optimal severity posterior given
   the same observation. Transport efficiency is the fraction of the achievable
   CRPS improvement that EG-MPT realizes. An efficiency near one means the
   update rule is close to optimal; a low efficiency means the mechanism, not
   the channel, is the bottleneck.

3. *When does the evidence gate fire correctly, and does it matter?*
   We score the gate as a detector of the true fault hypothesis and compare
   severity error on gated against ungated evidence.

Fairness: the bin edges, the channel, the pulse budget and the prior are shared
by construction, and quantities (1) and (2) are properties of the channel and
of an oracle rather than of any competitor.

Run with no arguments; results land in artifacts/analysis/mechanism/.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.experiments.mechanism import (
    CALIBRATION_GAIN,
    PlantSpec,
    current_invariance,
    ideal_coordinate,
    matched_coordinate,
    signature_confusability,
    signature_norm,
)
from utils.io import write_csv, write_json


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPOSITORY_ROOT / "artifacts" / "analysis" / "mechanism"
BIN_COUNT = 5
GAIN_GRID = np.round(np.linspace(0.15, 0.95, 17), 3)
NO_FAULT_GAIN = 1.0


def _sample(
    spec: PlantSpec,
    effector: int,
    gains: np.ndarray,
    draws: int,
    seed: int,
) -> np.ndarray:
    """Coordinates for each candidate gain, shape (len(gains), draws)."""
    rng = np.random.default_rng(seed)
    samples = np.zeros((len(gains), draws), dtype=np.float64)
    for row, gain in enumerate(gains):
        for draw in range(draws):
            samples[row, draw] = matched_coordinate(spec, effector, gain, rng)
    return samples


def _entropy(probabilities: np.ndarray) -> float:
    values = probabilities[probabilities > 0.0]
    return float(-(values * np.log2(values)).sum())


def _discrete_mutual_information(joint: np.ndarray) -> float:
    """I(G; observation) in bits from a joint table over (gain, outcome)."""
    joint = joint / joint.sum()
    marginal_gain = joint.sum(axis=1)
    marginal_outcome = joint.sum(axis=0)
    return (
        _entropy(marginal_gain)
        + _entropy(marginal_outcome)
        - _entropy(joint.reshape(-1))
    )


def information_decomposition(
    samples: np.ndarray,
    edges: np.ndarray,
    fine_bins: int = 40,
) -> dict[str, float]:
    """Severity information in the bin alone versus the full coordinate.

    ``I(G; C)`` uses the five deployed categorical bins. ``I(G; C, Z)`` refines
    each bin with the within-bin coordinate; a fine quantization of the
    coordinate is a lower bound on the continuous quantity and is what a
    practical method could exploit.
    """
    categorical = np.stack(
        [
            np.bincount(
                np.searchsorted(edges, row, side="right"),
                minlength=BIN_COUNT,
            )
            for row in samples
        ]
    ).astype(np.float64)
    low, high = float(samples.min()), float(samples.max())
    fine_edges = np.linspace(low, high, fine_bins + 1)[1:-1]
    refined = np.stack(
        [
            np.bincount(
                np.searchsorted(fine_edges, row, side="right"),
                minlength=fine_bins,
            )
            for row in samples
        ]
    ).astype(np.float64)
    coarse = _discrete_mutual_information(categorical)
    fine = _discrete_mutual_information(refined)
    return {
        "information_bin_bits": coarse,
        "information_bin_and_amplitude_bits": fine,
        "information_gap_bits": fine - coarse,
        "information_gap_fraction": (fine - coarse) / max(fine, 1.0e-12),
    }


def _crps(support: np.ndarray, probabilities: np.ndarray, truth: float) -> float:
    weights = probabilities / max(float(probabilities.sum()), 1.0e-12)
    first = float(weights @ np.abs(support - truth))
    spread = float(weights @ np.abs(support[:, None] - support[None, :]) @ weights)
    return first - 0.5 * spread


def _oracle_posterior(
    support: np.ndarray,
    coordinate: float,
    centers: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Bayes-optimal severity posterior given the realized coordinate.

    ``centers`` is the measured mean coordinate for each supported gain, so the
    oracle knows the true response curve including any nonlinearity. This is
    the best any procedure could do with the same single observation.
    """
    log_likelihood = -0.5 * np.square((coordinate - centers) / scale)
    log_likelihood -= log_likelihood.max()
    posterior = np.exp(log_likelihood)
    return posterior / posterior.sum()


def _transport_posterior(
    support: np.ndarray,
    coordinate: float,
    scale: float,
) -> np.ndarray:
    """The posterior EG-MPT actually forms, from the assumed linear model."""
    expected = (1.0 - support) / (1.0 - CALIBRATION_GAIN)
    log_likelihood = -0.5 * np.square((coordinate - expected) / scale)
    log_likelihood -= log_likelihood.max()
    posterior = np.exp(log_likelihood)
    return posterior / posterior.sum()


def transport_efficiency(
    spec: PlantSpec,
    effector: int,
    draws: int,
    seed: int,
) -> dict[str, float]:
    """Fraction of the achievable severity improvement that transport realizes."""
    support = GAIN_GRID.copy()
    samples = _sample(spec, effector, support, draws, seed)
    centers = samples.mean(axis=1)
    scale = max(float(samples.std(axis=1).mean()), 1.0e-6)
    uniform = np.full(len(support), 1.0 / len(support))

    # A method restricted to the deployed categorical channel cannot do better
    # than the Bayes posterior given the bin alone. That is the fair ceiling
    # for every baseline here, none of which reads the within-bin amplitude.
    edges = np.quantile(
        samples.reshape(-1),
        np.linspace(0.0, 1.0, BIN_COUNT + 1)[1:-1],
    )
    bin_counts = np.stack(
        [
            np.bincount(
                np.searchsorted(edges, row, side="right"),
                minlength=BIN_COUNT,
            )
            for row in samples
        ]
    ).astype(np.float64)
    bin_likelihood = (bin_counts + 1.0) / (bin_counts + 1.0).sum(
        axis=1,
        keepdims=True,
    )

    prior_score, oracle_score, transport_score, bin_score = [], [], [], []
    for row, truth in enumerate(support):
        for draw in range(draws):
            coordinate = float(samples[row, draw])
            outcome = int(np.searchsorted(edges, coordinate, side="right"))
            prior_score.append(_crps(support, uniform, truth))
            oracle_score.append(
                _crps(
                    support,
                    _oracle_posterior(support, coordinate, centers, scale),
                    truth,
                )
            )
            transport_score.append(
                _crps(
                    support,
                    _transport_posterior(support, coordinate, scale),
                    truth,
                )
            )
            posterior = bin_likelihood[:, outcome]
            bin_score.append(
                _crps(support, posterior / posterior.sum(), truth)
            )
    prior = float(np.mean(prior_score))
    oracle = float(np.mean(oracle_score))
    transport = float(np.mean(transport_score))
    categorical = float(np.mean(bin_score))
    achievable = prior - oracle
    return {
        "crps_uninformed_prior": prior,
        "crps_oracle": oracle,
        "crps_bin_only_bayes": categorical,
        "crps_transport": transport,
        "achievable_improvement": achievable,
        "realized_improvement": prior - transport,
        "transport_efficiency": (
            (prior - transport) / achievable if achievable > 1.0e-9 else float("nan")
        ),
        "bin_only_efficiency": (
            (prior - categorical) / achievable
            if achievable > 1.0e-9
            else float("nan")
        ),
    }


def gate_statistics(
    spec: PlantSpec,
    effector: int,
    draws: int,
    seed: int,
    fault_prior: float = 0.5,
) -> dict[str, float]:
    """Score the evidence gate as a detector of the true fault hypothesis.

    The gate opens when the categorical outcome is more likely under the fault
    than under the nominal hypothesis. Faulty draws use severities spread over
    the grid; healthy draws use unit effectiveness.
    """
    rng = np.random.default_rng(seed + 991)
    faulty_gains = GAIN_GRID
    faulty = _sample(spec, effector, faulty_gains, draws, seed + 1).reshape(-1)
    healthy = _sample(
        spec,
        effector,
        np.array([NO_FAULT_GAIN]),
        draws * len(faulty_gains),
        seed + 2,
    ).reshape(-1)

    mixture = np.concatenate((faulty, healthy))
    edges = np.quantile(mixture, np.linspace(0.0, 1.0, BIN_COUNT + 1)[1:-1])

    def channel(values: np.ndarray) -> np.ndarray:
        counts = np.bincount(
            np.searchsorted(edges, values, side="right"),
            minlength=BIN_COUNT,
        ).astype(np.float64)
        return (counts + 1.0) / (counts + 1.0).sum()

    fault_channel = channel(faulty)
    nominal_channel = channel(healthy)
    log_ratio = np.log(fault_channel) - np.log(nominal_channel)

    def opens(values: np.ndarray) -> np.ndarray:
        return log_ratio[np.searchsorted(edges, values, side="right")] > 0.0

    true_positive = float(opens(faulty).mean())
    false_positive = float(opens(healthy).mean())
    precision_denominator = (
        fault_prior * true_positive + (1.0 - fault_prior) * false_positive
    )
    # What the gate protects against: on a healthy actuator the ungated rule
    # still reads an effectiveness off the coordinate. Its distance from one is
    # the severity error the gate suppresses.
    implied_gain = 1.0 - healthy * (1.0 - CALIBRATION_GAIN)
    del rng
    return {
        "gate_recall": true_positive,
        "gate_false_open_rate": false_positive,
        "gate_precision": (
            fault_prior * true_positive / precision_denominator
            if precision_denominator > 0.0
            else float("nan")
        ),
        "ungated_healthy_gain_error": float(np.mean(np.abs(implied_gain - 1.0))),
    }


def evaluate(spec: PlantSpec, label: str, draws: int, seed: int) -> dict:
    effector = (spec.current_effector + 1) % spec.effectors
    support = GAIN_GRID.copy()
    samples = _sample(spec, effector, support, draws, seed)
    mixture = samples.reshape(-1)
    edges = np.quantile(mixture, np.linspace(0.0, 1.0, BIN_COUNT + 1)[1:-1])

    record: dict = {
        "setting": label,
        "saturation": spec.saturation,
        "deadband": spec.deadband,
        "coupling": spec.coupling,
        "mismatch": spec.mismatch,
        "process_noise": spec.process_noise,
        "signature_norm": signature_norm(spec, effector),
        "signature_confusability": signature_confusability(spec),
        "current_invariance_mse": current_invariance(
            spec,
            np.random.default_rng(seed),
        ),
        "coordinate_bias": float(
            np.mean(
                [
                    samples[row].mean() - ideal_coordinate(gain)
                    for row, gain in enumerate(support)
                ]
            )
        ),
    }
    record.update(information_decomposition(samples, edges))
    record.update(transport_efficiency(spec, effector, draws, seed))
    record.update(gate_statistics(spec, effector, max(draws // 2, 8), seed))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    draws = 12 if arguments.smoke else arguments.draws

    base = PlantSpec()
    settings: list[tuple[str, PlantSpec]] = [("reference", base)]
    settings += [
        (f"noise_{value:.2f}", replace(base, process_noise=value, measurement_noise=value))
        for value in (0.02, 0.05, 0.10, 0.20)
    ]
    settings += [
        (f"deadband_{value:.2f}", replace(base, deadband=value))
        for value in (0.15, 0.30, 0.45)
    ]
    settings += [
        (f"saturation_{value:.2f}", replace(base, saturation=value))
        for value in (0.4, 0.8)
    ]
    settings += [
        (f"coupling_{value:.2f}", replace(base, coupling=value))
        for value in (0.3, 0.5, 0.7)
    ]
    settings += [
        (f"mismatch_{value:.2f}", replace(base, mismatch=value))
        for value in (0.10, 0.20)
    ]

    records = []
    for index, (label, spec) in enumerate(settings):
        print(f"[mechanism] {label}")
        records.append(evaluate(spec, label, draws, seed=4_000 + 17 * index))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "mechanism.csv", records)
    write_json(OUTPUT / "mechanism.json", {"records": records, "bins": BIN_COUNT})

    header = (
        f"{'setting':<18}{'gap(bits)':>11}{'binOnly':>9}{'transport':>11}"
        f"{'recall':>8}{'falseopen':>11}"
    )
    print("\n" + header)
    print(" " * 18 + f"{'':>11}{'efficiency ->':>20}")
    for record in records:
        print(
            f"{record['setting']:<18}"
            f"{record['information_gap_bits']:>11.3f}"
            f"{record['bin_only_efficiency']:>9.3f}"
            f"{record['transport_efficiency']:>11.3f}"
            f"{record['gate_recall']:>8.3f}"
            f"{record['gate_false_open_rate']:>11.3f}"
        )
    print(f"\nwrote {OUTPUT}")


if __name__ == "__main__":
    main()
