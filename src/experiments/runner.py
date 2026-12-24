from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from pathlib import Path
from typing import Any, TypeVar

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from src.data import TransitionDataset, collect_transitions
from src.experiments.aggregate import aggregate_experiment
from src.experiments.specs import ExperimentSpec, Setting
from src.mujoco_readiness import evaluate_mujoco_readiness
from src.training import train_world_model
from utils.io import write_json
from utils.seed import seed_everything


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIRECTORY = REPOSITORY_ROOT / "configs"
T = TypeVar("T")


def _parser(spec: ExperimentSpec) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"{spec.experiment_id}: {spec.title}. With no filters, run every "
            "setting, environment, Table-1 method, and seeds 0--4."
        )
    )
    parser.add_argument("--env", action="append", dest="environments")
    parser.add_argument("--setting", action="append", dest="settings")
    parser.add_argument("--method", action="append", dest="methods")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use tiny calibration/trial counts while preserving the backend.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected jobs without collecting, training, or evaluating.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun jobs even when a matching summary already exists.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue remaining jobs after a failure and report all failures.",
    )
    return parser


def _select(
    requested: list[T] | None,
    available: tuple[T, ...],
    name: str,
) -> tuple[T, ...]:
    if not requested:
        return available
    invalid = sorted(set(requested) - set(available))
    if invalid:
        raise ValueError(f"Unknown {name}: {invalid}; available={list(available)}")
    return tuple(value for value in available if value in requested)


def _setting_select(
    requested: list[str] | None,
    available: tuple[Setting, ...],
) -> tuple[Setting, ...]:
    slugs = tuple(setting.slug for setting in available)
    selected = _select(requested, slugs, "setting")
    return tuple(setting for setting in available if setting.slug in selected)


def _compose_config(overrides: list[str]) -> DictConfig:
    with initialize_config_dir(
        version_base=None,
        config_dir=str(CONFIG_DIRECTORY),
    ):
        cfg = compose(config_name="config", overrides=overrides)
    OmegaConf.resolve(cfg)
    return cfg


def _asset_config(environment: str, device: str) -> DictConfig:
    return _compose_config(
        [
            f"paths.root={REPOSITORY_ROOT}",
            f"env={environment}",
            "experiment=paper",
            "monitor=ours",
            "seed=0",
            f"device={device}",
        ]
    )


def _ensure_nominal_assets(environment: str, device: str) -> None:
    cfg = _asset_config(environment, device)
    dataset_path = Path(str(cfg.paths.dataset))
    checkpoint_path = Path(str(cfg.paths.checkpoint))
    if dataset_path.exists():
        dataset = TransitionDataset.load(dataset_path)
        print(
            f"[assets:{environment}] reuse dataset {dataset_path} "
            f"({len(dataset)} transitions)"
        )
    else:
        print(f"[assets:{environment}] collect nominal dataset -> {dataset_path}")
        seed_everything(int(cfg.seed))
        dataset = collect_transitions(cfg)
        dataset.save(dataset_path)
    if checkpoint_path.exists():
        print(f"[assets:{environment}] reuse checkpoint {checkpoint_path}")
    else:
        print(f"[assets:{environment}] train nominal model -> {checkpoint_path}")
        train_world_model(cfg)


def _output_directory(
    spec: ExperimentSpec,
    setting: Setting,
    environment: str,
    method: str,
    seed: int,
) -> Path:
    root = REPOSITORY_ROOT / "artifacts" / spec.experiment_id
    job_name = f"{environment}_{method}_seed{seed}"
    if spec.number == 1 and setting.slug == "baseline":
        return root / environment / job_name
    return root / setting.slug / environment / job_name


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _job_payload(
    spec: ExperimentSpec,
    setting: Setting,
    environment: str,
    method: str,
    seed: int,
    overrides: list[str],
    expected_trials: int,
) -> dict[str, Any]:
    payload = {
        "experiment_id": spec.experiment_id,
        "title": spec.title,
        "backend": spec.backend,
        "setting": setting.slug,
        "setting_label": setting.label,
        "environment": environment,
        "method": method,
        "seed": seed,
        "expected_trials": expected_trials,
        "overrides": overrides,
    }
    payload["fingerprint"] = _fingerprint(payload)
    return payload


def _completed(
    output: Path,
    payload: dict[str, Any],
    *,
    force: bool,
) -> bool:
    if force:
        return False
    summary_path = output / "summary.json"
    if not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    basic_match = (
        str(summary.get("environment")) == payload["environment"]
        and str(summary.get("monitor")) == payload["method"]
        and int(summary.get("seed", -1)) == payload["seed"]
        and int(summary.get("trials", 0)) >= payload["expected_trials"]
    )
    if not basic_match:
        return False
    stored = output / "job.json"
    if not stored.exists():
        return False
    metadata = json.loads(stored.read_text(encoding="utf-8"))
    return metadata.get("fingerprint") == payload["fingerprint"]


def _smoke_overrides() -> list[str]:
    return [
        "mujoco.trials=2",
        "mujoco.calibration_episodes=4",
        "mujoco.decision_calibration_episodes=4",
        "mujoco.alert_calibration_trials=20",
        "mujoco.reveal_calibration_trials=20",
        "mujoco.save_trajectories=false",
    ]


def _run_mujoco_job(
    spec: ExperimentSpec,
    setting: Setting,
    environment: str,
    method: str,
    seed: int,
    device: str,
    smoke: bool,
    force: bool,
) -> str:
    output = _output_directory(
        spec,
        setting,
        environment,
        method,
        seed,
    )
    overrides = [
        f"paths.root={REPOSITORY_ROOT}",
        f"paths.experiment_dir={output}",
        f"env={environment}",
        "experiment=paper",
        f"monitor={method}",
        f"seed={seed}",
        f"device={device}",
        *setting.for_environment(environment),
    ]
    if smoke:
        overrides.extend(_smoke_overrides())
    payload = _job_payload(
        spec,
        setting,
        environment,
        method,
        seed,
        overrides,
        2 if smoke else 50,
    )
    if _completed(output, payload, force=force):
        print(f"[skip] {output}")
        return "skipped"
    cfg = _compose_config(overrides)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "job.json", payload)
    summary = evaluate_mujoco_readiness(cfg)
    summary.update(
        {
            "experiment_id": spec.experiment_id,
            "experiment_title": spec.title,
            "experiment_setting": setting.slug,
            "experiment_setting_label": setting.label,
            "job_fingerprint": payload["fingerprint"],
        }
    )
    write_json(output / "summary.json", summary)
    return "completed"


def _run_non_mujoco(
    spec: ExperimentSpec,
    args: argparse.Namespace,
    environments: tuple[str, ...],
    settings: tuple[Setting, ...],
    methods: tuple[str, ...],
    seeds: tuple[int, ...],
) -> None:
    if spec.backend == "cross_physics":
        from src.experiments.cross_physics import run_cross_physics_suite

        run_cross_physics_suite(
            spec,
            environments=environments,
            settings=settings,
            methods=methods,
            seeds=seeds,
            smoke=bool(args.smoke),
            force=bool(args.force),
            dry_run=bool(args.dry_run),
            keep_going=bool(args.keep_going),
        )
        return
    if spec.backend == "native":
        from src.experiments.native_benchmarks import run_native_suite

        run_native_suite(
            spec,
            environments=environments,
            settings=settings,
            methods=methods,
            seeds=seeds,
            smoke=bool(args.smoke),
            force=bool(args.force),
            dry_run=bool(args.dry_run),
            keep_going=bool(args.keep_going),
        )
        return
    raise ValueError(f"Unsupported backend: {spec.backend}")


def run_experiment(spec: ExperimentSpec) -> None:
    args = _parser(spec).parse_args()
    environments = _select(args.environments, spec.environments, "environment")
    settings = _setting_select(args.settings, spec.settings)
    methods = _select(args.methods, spec.methods, "method")
    seeds = _select(args.seeds, spec.seeds, "seed")
    total = len(environments) * len(settings) * len(methods) * len(seeds)
    print(
        f"{spec.experiment_id}: {spec.title}\n"
        f"backend={spec.backend}, environments={len(environments)}, "
        f"settings={len(settings)}, methods={len(methods)}, "
        f"seeds={len(seeds)}, jobs={total}"
    )
    if spec.backend != "mujoco":
        _run_non_mujoco(
            spec,
            args,
            environments,
            settings,
            methods,
            seeds,
        )
        return
    if args.dry_run:
        for setting in settings:
            for environment in environments:
                for method in methods:
                    for seed in seeds:
                        print(
                            _output_directory(
                                spec,
                                setting,
                                environment,
                                method,
                                seed,
                            )
                        )
        return
    for environment in environments:
        _ensure_nominal_assets(environment, str(args.device))

    failures: list[dict[str, Any]] = []
    completed = 0
    skipped = 0
    for setting in settings:
        for environment in environments:
            for method in methods:
                for seed in seeds:
                    print(
                        f"\n[{spec.experiment_id}] setting={setting.slug} "
                        f"env={environment} method={method} seed={seed}"
                    )
                    try:
                        status = _run_mujoco_job(
                            spec,
                            setting,
                            environment,
                            method,
                            seed,
                            str(args.device),
                            bool(args.smoke),
                            bool(args.force),
                        )
                        completed += int(status == "completed")
                        skipped += int(status == "skipped")
                    except Exception as error:
                        failures.append(
                            {
                                "setting": setting.slug,
                                "environment": environment,
                                "method": method,
                                "seed": seed,
                                "error": repr(error),
                                "traceback": traceback.format_exc(),
                            }
                        )
                        if not args.keep_going:
                            raise
    root = REPOSITORY_ROOT / "artifacts" / spec.experiment_id
    aggregate = aggregate_experiment(
        spec.experiment_id,
        root,
        allowed_methods=spec.methods,
    )
    if failures:
        write_json(root / "failures.json", {"failures": failures})
    print(
        f"\n{spec.experiment_id} finished: completed={completed}, "
        f"skipped={skipped}, failures={len(failures)}, aggregate={aggregate}"
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} jobs failed; see {root / 'failures.json'}"
        )
