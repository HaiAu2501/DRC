<div align="center">

# Diagnose, Recover, Certify

### Task Readiness under Hidden Dynamics Changes

Nguyen Viet Tuan Kiet and Huynh Thi Thanh Binh<br>
Hanoi University of Science and Technology

[![AAAI 2027 Oral](https://img.shields.io/badge/AAAI_2027-Oral-d62728)](https://arxiv.org/abs/2609.20304)
[![arXiv](https://img.shields.io/badge/arXiv-2609.20304-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.20304)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776ab?logo=python&logoColor=white)](#installation)

**Oral presentation at AAAI 2027, Montréal, Canada**

</div>

A robot walks through a warehouse while a motor in its right shoulder quietly
wears out. Nothing looks wrong, because walking barely uses that motor. The next
task might need it.

This repository studies that situation. Before the next task is announced, the
agent has to **diagnose** the hidden change and prepare to **recover** from it
with very few interactions. Once the task is known, it has to **certify** whether
the recovered policy can be trusted on it.

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/1_hidden.png" width="100%" alt="A motor gets weak"><br>
      <b>1. A motor gets weak</b><br>
      Walking barely uses it, so the sensors look normal.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/2_budget.png" width="100%" alt="The next task is unknown"><br>
      <b>2. The next task is unknown</b><br>
      The robot has a small test budget to get ready before the task is announced.
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/3_diagnose.png" width="100%" alt="Diagnose"><br>
      <b>3. Diagnose</b><br>
      Short pulses to each motor reveal which one is weak.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/4_gate.png" width="100%" alt="Measure"><br>
      <b>4. Measure</b><br>
      Only real evidence of a fault updates the estimate of the remaining strength.
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/5_recover.png" width="100%" alt="Recover"><br>
      <b>5. Recover</b><br>
      At most two test runs refine the estimate and correct the command.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/6_certify.png" width="100%" alt="Certify"><br>
      <b>6. Certify</b><br>
      Each task is deployed only if its lower bound is high enough. Otherwise the robot uses a safe fallback.
    </td>
  </tr>
</table>

The method, **Evidence-Gated Matched-Pulse Transport (EG-MPT)**, works in two
stages:

1. **Diagnose.** Short matched pulses test the unused actuators and update a
   belief over which one changed. When a pulse supports a fault, its amplitude
   also updates a belief over how severe the fault is.
2. **Recover and certify.** Both beliefs initialize the recovery stage, which
   spends at most a few trajectories, corrects the policy, and computes a lower
   bound on the return of every future task. Tasks below the required return
   fall back to the nominal policy.

## Installation

Python 3.10 to 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Quick start

These commands need no GPU and no trained model:

```bash
python evaluate_mujoco.py env=hopper experiment=smoke monitor=ours
python experiments/exp_N7.py --smoke --seed 0 --method ours
python experiments/exp_M1.py --smoke
```

## Reproducing the experiments

Each script runs all methods with seeds 0 to 4, skips finished jobs, and writes
`artifacts/<experiment>/aggregate.csv` with one row per job.

| Result | Command |
|---|---|
| Readiness on six MuJoCo systems | `python experiments/exp_01.py` |
| Fault severity, recalibrated at each gain | `python experiments/exp_02.py` |
| Transfer from one calibration fault to unseen gains | `python experiments/exp_03.py` |
| Recovery budget and mechanism diagnostics | `python experiments/exp_04.py` |
| Diagnosis deadline | `python experiments/exp_05.py` |
| Calibration sensitivity (figure) | `python experiments/exp_06.py && python plots/sensitivity.py` |
| Future-task risk profiles | `python experiments/exp_07.py` |
| Matched-response strength | `python experiments/exp_08.py` |
| Pendulum and Acrobot without recovery | `python experiments/exp_09.py` |
| BipedalWalker and CarRacing | `python experiments/exp_10.py` |
| Inventory management | `python experiments/exp_12.py` |
| Compact plants, eleven families | `python experiments/exp_M1.py` |
| CartPole directional control | `python experiments/exp_N1.py` |
| Pendulum directional control | `python experiments/exp_N6.py` |
| Unseen severity on Box2D and evidence-gate ablation | `python experiments/exp_N7.py` |
| Recovery-budget curves and transport calibration (figures) | `python experiments/exp_N8.py && python analysis/transport_calibration.py && python plots/recovery_budget.py` |
| Known-model mechanism study (figure) | `python analysis/mechanism.py && python plots/mechanism.py` |

Figures are written to `artifacts/figures/`.

Useful options for every `exp_*.py` except `exp_M1.py`:

```bash
--env NAME --setting NAME --method NAME --seed N   # run a subset; repeatable
--dry-run                                          # list the jobs only
--smoke                                            # tiny run to check the setup
--device cuda                                      # MuJoCo experiments
```

Smoke and full runs share the same output folder, so delete the smoke results
in `artifacts/` before starting a full run.

### MuJoCo world models

Experiments 01 to 08 use one learned world model per environment. The first run
collects 500,000 transitions and trains the model; later runs reuse
`artifacts/datasets/` and `artifacts/checkpoints/`. A GPU is recommended. The
two steps can also be run separately:

```bash
python collect.py env=ant experiment=paper seed=0
python train.py env=ant experiment=paper device=cuda seed=0
```

### Main columns of `aggregate.csv`

| Column | Meaning |
|---|---|
| `detected_before_reveal_mean` | Detection rate on changed trials |
| `selective_future_return_mean` | Selective return over all future tasks |
| `overall_regret_mean` | Future-task regret |
| `stage2_changed_gain_error_after_mean` | Gain MAE of the changed actuator |
| `gain_posterior_crps_mean` | CRPS of the severity belief on changed trials (Box2D) |
| `stage2_certificate_violation_rate` | Accepted tasks whose return falls below the certified bound |
| `abstention_rate` | Tasks sent to the fallback policy |

## Methods

| Name | Method |
|---|---|
| `ours` | EG-MPT |
| `random` | Random diagnostic trajectory |
| `bayes_risk` | Largest expected Bayes-risk reduction |
| `bandit_qcd` | Bandit quickest change detection |
| `sept` | Fixed open-loop identification schedule |
| `asid_fim` | A-optimal Fisher information (ASID) |
| `opax` | Task-agnostic information gain (OPAX) |
| `task_oed` | Task-weighted experiment design |
| `matched_pulse` | EG-MPT without evidence transport |
| `ours_nogate` | EG-MPT without the evidence gate |

All methods share the diagnostic trajectories, calibration data, interaction
budgets, recovery likelihood, and certificate.

## Layout

```text
assets/                 README figures
src/ours/               EG-MPT
src/monitors/           baselines and the shared monitor interface
src/readiness/          problem definition
src/mujoco_readiness/   two-stage protocol on MuJoCo with learned world models
src/experiments/        experiment specifications and the other benchmarks
experiments/            one script per experiment
analysis/, plots/       mechanism and calibration studies, figures
configs/                Hydra configuration
tests/                  unit tests
```

## Citation

```bibtex
@inproceedings{kiet2027diagnose,
  title     = {Diagnose, Recover, Certify: Task Readiness under Hidden Dynamics Changes},
  author    = {Nguyen Viet Tuan Kiet and Huynh Thi Thanh Binh},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Oral presentation. arXiv:2609.20304}
}
```
