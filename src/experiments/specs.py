from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


TABLE1_METHODS = (
    "random",
    "bayes_risk",
    "bandit_qcd",
    "sept",
    "asid_fim",
    "opax",
    "task_oed",
    "ours",
)

PAPER_SEEDS = (0, 1, 2, 3, 4)
MUJOCO_CORE = ("ant", "halfcheetah", "hopper", "walker2d")
MUJOCO_ALL = (
    "ant",
    "halfcheetah",
    "hopper",
    "humanoid",
    "swimmer",
    "walker2d",
)


@dataclass(frozen=True)
class Setting:
    slug: str
    label: str
    overrides: tuple[str, ...] = ()
    environment_overrides: dict[str, tuple[str, ...]] = field(
        default_factory=dict
    )

    def for_environment(self, environment: str) -> tuple[str, ...]:
        return self.overrides + self.environment_overrides.get(
            environment,
            (),
        )


@dataclass(frozen=True)
class ExperimentSpec:
    number: int
    title: str
    backend: Literal["mujoco", "cross_physics", "native"]
    environments: tuple[str, ...]
    settings: tuple[Setting, ...]
    experiment_id_override: str | None = None
    methods: tuple[str, ...] = TABLE1_METHODS
    seeds: tuple[int, ...] = PAPER_SEEDS
    primary_metric: str = "overall_regret_mean"
    primary_mode: Literal["min", "max"] = "min"

    @property
    def experiment_id(self) -> str:
        return self.experiment_id_override or f"exp_{self.number:02d}"


def _gain_setting(gain: float, *, calibration_gain: float | None = None) -> Setting:
    label = f"true gain {gain:.2f}"
    calibration = gain if calibration_gain is None else calibration_gain
    return Setting(
        slug=f"g{gain:.2f}".replace(".", "p"),
        label=label,
        overrides=(
            f"mujoco.changed_gain={gain}",
            f"mujoco.calibration_gain={calibration}",
        ),
    )


def _uniform_profile(action_dim: int) -> list[float]:
    probability = 1.0 / (action_dim - 1)
    return [0.0, *([probability] * (action_dim - 1))]


def _head_profile(action_dim: int) -> list[float]:
    weights = list(range(action_dim - 1, 0, -1))
    total = float(sum(weights))
    return [0.0, *[value / total for value in weights]]


def _rare_critical_severity(action_dim: int) -> list[float]:
    values = [1.0] * (action_dim - 1)
    values[-1] = float(2 * action_dim)
    return [0.0, *values]


def _list_override(name: str, values: list[float]) -> str:
    payload = ",".join(f"{value:.8g}" for value in values)
    return f"{name}=[{payload}]"


def _task_profile_setting(slug: str, label: str, profile: str) -> Setting:
    dimensions = {"ant": 8, "halfcheetah": 6, "walker2d": 6}
    overrides: dict[str, tuple[str, ...]] = {}
    for environment, action_dim in dimensions.items():
        if profile == "uniform":
            probabilities = _uniform_profile(action_dim)
            severities = [0.0, *([1.0] * (action_dim - 1))]
        elif profile == "head":
            probabilities = _head_profile(action_dim)
            severities = [0.0, *([1.0] * (action_dim - 1))]
        elif profile == "rare_critical":
            probabilities = _head_profile(action_dim)
            severities = _rare_critical_severity(action_dim)
        else:
            raise ValueError(f"Unknown task profile: {profile}")
        overrides[environment] = (
            _list_override(
                "env.mechanisms.task_probabilities",
                probabilities,
            ),
            _list_override(
                "env.mechanisms.task_severities",
                severities,
            ),
        )
    return Setting(
        slug=slug,
        label=label,
        environment_overrides=overrides,
    )


EXPERIMENTS = {
    1: ExperimentSpec(
        number=1,
        title="Stage-wise MuJoCo dormant-actuator readiness",
        backend="mujoco",
        environments=MUJOCO_ALL,
        settings=(Setting("baseline", "paper protocol"),),
    ),
    2: ExperimentSpec(
        number=2,
        title="In-distribution continuous fault severity",
        backend="mujoco",
        environments=MUJOCO_CORE,
        settings=tuple(
            _gain_setting(value)
            for value in (0.20, 0.35, 0.50, 0.65, 0.80)
        ),
    ),
    3: ExperimentSpec(
        number=3,
        title="Transfer from one calibration fault to unseen severities",
        backend="mujoco",
        environments=("ant", "halfcheetah", "walker2d", "humanoid"),
        settings=tuple(
            _gain_setting(value, calibration_gain=0.35)
            for value in (0.20, 0.50, 0.65, 0.80)
        ),
    ),
    4: ExperimentSpec(
        number=4,
        title="Stage-2 recovery-budget scarcity",
        backend="mujoco",
        environments=MUJOCO_CORE,
        settings=tuple(
            Setting(
                slug=f"budget_{budget}",
                label=f"Stage-2 budget {budget}",
                overrides=(f"stage2.interaction_budget={budget}",),
            )
            for budget in (0, 1, 2, 4)
        ),
    ),
    5: ExperimentSpec(
        number=5,
        title="Short diagnosis-to-reveal deadline",
        backend="mujoco",
        environments=("ant", "halfcheetah", "walker2d", "humanoid"),
        settings=tuple(
            Setting(
                slug=f"postchange_probes_{count}",
                label=f"{count} post-change probe opportunities",
                overrides=(
                    "mujoco.change_episode_min=10",
                    "mujoco.change_episode_max=10",
                    f"mujoco.reveal_episode_min={10 + 5 * count}",
                    f"mujoco.reveal_episode_max={10 + 5 * count}",
                    "mujoco.comparison_probe_period=5",
                    "monitor.period=5",
                ),
            )
            for count in (1, 2, 4, 6)
        ),
    ),
    6: ExperimentSpec(
        number=6,
        title="Categorical bottleneck and calibration budget",
        backend="mujoco",
        environments=MUJOCO_CORE,
        settings=(
            *tuple(
                Setting(
                    slug=f"bins_{bins}",
                    label=f"{bins} categorical bins",
                    overrides=(
                        f"mujoco.calibration_bins={bins}",
                        "mujoco.calibration_episodes=100",
                    ),
                )
                for bins in (2, 3, 5, 9)
            ),
            *tuple(
                Setting(
                    slug=f"calibration_{episodes}",
                    label=f"{episodes} calibration episodes",
                    overrides=(
                        "mujoco.calibration_bins=5",
                        f"mujoco.calibration_episodes={episodes}",
                    ),
                )
                for episodes in (25, 50, 200)
            ),
        ),
    ),
    7: ExperimentSpec(
        number=7,
        title="Future-task risk profiles",
        backend="mujoco",
        environments=("ant", "halfcheetah", "walker2d"),
        settings=(
            _task_profile_setting("uniform", "uniform task risk", "uniform"),
            _task_profile_setting("head_heavy", "head-heavy task prior", "head"),
            _task_profile_setting(
                "rare_critical",
                "rare but critical tail task",
                "rare_critical",
            ),
        ),
    ),
    8: ExperimentSpec(
        number=8,
        title="Matched-response strength",
        backend="mujoco",
        environments=("ant", "halfcheetah", "walker2d"),
        settings=tuple(
            Setting(
                slug=f"amplitude_{amplitude:.2f}".replace(".", "p"),
                label=f"probe amplitude {amplitude:.2f}",
                overrides=(f"mujoco.probe_amplitude={amplitude}",),
            )
            for amplitude in (0.10, 0.15, 0.25, 0.35)
        ),
    ),
    9: ExperimentSpec(
        number=9,
        title="Zero-recovery-budget Classic-Control directional readiness",
        backend="native",
        environments=("pendulum", "acrobot"),
        settings=tuple(
            Setting(
                slug=f"critical_g{gain:.2f}".replace(".", "p"),
                label=f"zero recovery probes, true gain {gain:.2f}",
                overrides=(
                    f"native.changed_gain={gain}",
                    "native.stage2_budget=0",
                ),
            )
            for gain in (0.35, 0.50, 0.65)
        ),
    ),
    10: ExperimentSpec(
        number=10,
        title="Cross-physics dormant-actuator transfer",
        backend="cross_physics",
        environments=("bipedal_walker", "car_racing"),
        settings=tuple(
            Setting(
                slug=f"g{gain:.2f}".replace(".", "p"),
                label=f"true gain {gain:.2f}",
                overrides=(f"cross_physics.changed_gain={gain}",),
            )
            for gain in (0.30, 0.50, 0.70)
        ),
    ),
    12: ExperimentSpec(
        number=12,
        title="GymInvMgmt supplier-yield and service-contract readiness",
        backend="native",
        environments=(
            "inventory_backlog",
            "inventory_lost_sales",
            "supply_network",
        ),
        settings=(
            *tuple(
                Setting(
                    slug=f"yield_{gain:.1f}".replace(".", "p"),
                    label=f"supplier yield {gain:.1f}",
                    overrides=(f"native.changed_gain={gain}",),
                )
                for gain in (0.4, 0.6, 0.8)
            ),
            Setting(
                "demand_shock",
                "nonstationary demand shock",
                (
                    "native.changed_gain=0.6",
                    "native.demand_stress=2.0",
                ),
            ),
        ),
    ),
    101: ExperimentSpec(
        number=101,
        experiment_id_override="exp_N1",
        title="CartPole directional-actuator allocation under dormant drift",
        backend="native",
        environments=("n1_cartpole_allocation",),
        settings=tuple(
            Setting(
                slug=f"gain_{gain:.2f}".replace(".", "p"),
                label=f"directional actuator gain {gain:.2f}",
                overrides=(
                    f"native.changed_gain={gain}",
                    "native.stage2_budget=0",
                    "native.coordinate_scale=0.06",
                    "native.no_change_probability=0.10",
                    "native.right_task_mass=0.40",
                    "native.left_task_mass=0.60",
                    "native.right_task_severity=1.0",
                    "native.left_task_severity=2.5",
                    "native.right_probe_cost=0.01",
                    "native.left_probe_cost=0.05",
                    "native.nuisance_strength=0.20",
                ),
            )
            for gain in (0.25, 0.35, 0.45)
        ),
        primary_metric="stability_regret_mean",
        primary_mode="min",
    ),
    106: ExperimentSpec(
        number=106,
        experiment_id_override="exp_N6",
        title="Pendulum directional-actuator allocation under dormant drift",
        backend="native",
        environments=("n6_pendulum",),
        settings=tuple(
            Setting(
                slug=f"gain_{gain:.2f}".replace(".", "p"),
                label=f"directional actuator gain {gain:.2f}",
                overrides=(
                    f"native.changed_gain={gain}",
                    "native.stage2_budget=0",
                    "native.coordinate_scale=0.06",
                    "native.no_change_probability=0.10",
                    "native.right_task_mass=0.40",
                    "native.left_task_mass=0.60",
                    "native.right_task_severity=1.0",
                    "native.left_task_severity=2.5",
                    "native.right_probe_cost=0.01",
                    "native.left_probe_cost=0.05",
                    "native.nuisance_strength=0.00",
                ),
            )
            for gain in (0.25, 0.35, 0.45)
        ),
        primary_metric="overall_regret_mean",
        primary_mode="min",
    ),
    107: ExperimentSpec(
        number=107,
        experiment_id_override="exp_N7",
        title=(
            "Box2D unseen-severity readiness with and without a recovery budget"
        ),
        backend="cross_physics",
        environments=("bipedal_walker", "bipedal_walker_hardcore"),
        # Every true gain differs from the 0.35 calibration fault, so the
        # categorical channel is never informed about the realized severity.
        settings=tuple(
            Setting(
                slug=f"g{gain:.2f}_budget{budget}".replace(".", "p"),
                label=f"unseen gain {gain:.2f}, Stage-2 budget {budget}",
                overrides=(
                    f"cross_physics.changed_gain={gain}",
                    f"cross_physics.stage2_budget={budget}",
                ),
            )
            for budget in (0, 1)
            for gain in (0.20, 0.50, 0.65)
        ),
        # matched_pulse isolates the contribution of transport from the shared
        # detector; ours_nogate isolates the evidence gate.
        methods=TABLE1_METHODS + ("matched_pulse", "ours_nogate"),
        primary_metric="overall_regret_mean",
        primary_mode="min",
    ),
    108: ExperimentSpec(
        number=108,
        experiment_id_override="exp_N8",
        title=(
            "How many recovery trajectories is evidence transport worth?"
        ),
        backend="cross_physics",
        environments=("bipedal_walker", "bipedal_walker_hardcore"),
        settings=tuple(
            Setting(
                slug=f"g{gain:.2f}_budget{budget}".replace(".", "p"),
                label=f"unseen gain {gain:.2f}, Stage-2 budget {budget}",
                overrides=(
                    f"cross_physics.changed_gain={gain}",
                    f"cross_physics.stage2_budget={budget}",
                ),
            )
            for budget in (0, 1, 2, 3)
            for gain in (0.20, 0.50)
        ),
        methods=TABLE1_METHODS + ("matched_pulse",),
        primary_metric="overall_regret_mean",
        primary_mode="min",
    ),
}


def get_experiment(number: int) -> ExperimentSpec:
    try:
        return EXPERIMENTS[int(number)]
    except KeyError as error:
        raise ValueError(f"Unknown experiment number: {number}") from error
