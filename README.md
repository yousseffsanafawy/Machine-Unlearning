# Forget Me | Identity-level machine unlearning for face recognition

Can a face classifier stop recognizing one person while still recognizing everyone else? We compared three updates to an ImageNet-pretrained ResNet-18 against a model trained without the target identity on Labeled Faces in the Wild (LFW).

**[Read the final report (PDF)](Report.pdf)** · **[Download the presentation (PowerPoint, 24 slides)](Machine-Unlearning.pptx)** · [Run the demo](demo/README.md)

## What we found

SalUn and random labeling produced zero accepted target matches. SalUn retained 2.58 percentage points more macro F1 than random labeling and used 79% less compute time than retraining on the NVIDIA L4. Fine-tuning preserved the highest retained macro F1, but still accepted some target matches.

| Method | Accepted target | Retained macro F1 | Probe balanced accuracy | Mean compute |
|---|---:|---:|---:|---:|
| Original | 89.73% | 91.19% | 94.17% | 36.24 s |
| Retrain | 0.00% | 91.25% | 76.17% | 34.76 s |
| Fine-tuning | 5.13% | 92.55% | 94.05% | 11.12 s |
| Random labeling | 0.00% | 87.25% | 91.04% | 6.86 s |
| SalUn | 0.00% | 89.83% | 90.33% | 7.22 s |

A separate classifier could still distinguish the target from SalUn features, scoring 14.16 percentage points above Retrain. **Zero accepted matches do not establish complete erasure.** Retrain has no target class. Update times assume an existing Original model.

Percentage-point differences use the displayed percentages. The [official test results](results/03_final_evaluation/README.md) average five targets within each of three seeds. The [source CSV](results/03_final_evaluation/across_seeds_summary.csv) includes standard deviations. See the [team handoff](docs/PROJECT_HANDOFF.md), [progress log](PROGRESS.md), [research plan](PLAN.md) and [sprint specification](SPRINTS.md) for the full workflow.

## Run the interactive demo

From this repository root with Docker Desktop running, use the following command.

```sh
docker compose up -d --build --wait
```

Open [Forget Me](http://127.0.0.1:3000). Start with P25, seed 0 and SalUn. Switch between Experiment and Results. The default build presents verified test and validation measurements offline after provisioning. The optional CPU mode requires private validation assets and stored weights.

[Demo walkthrough](demo/README.md) | [Research summary](docs/REPORT.md) | [Limitations](docs/LIMITATIONS.md) | [One-hour discussion guide](docs/explain/QA.md)

## Status

**Final evaluation, demo and presentation complete.** All 63 training jobs and 57 synthetic evaluator tests passed. [Official test results](results/03_final_evaluation/README.md) are complete across three seeds. The test set is closed.

| Question | Where to look |
|---|---|
| Which images can each step use? | [Split protocol](docs/DATA_PROTOCOL.md) |
| How were the settings chosen? | [P25 validation pilot](results/01_p25_seed0_validation/README.md) and [frozen settings](configs/unlearning/README.md) |
| What happened across three seeds? | [Experiment 02 validation](results/02_multi_seed_validation/README.md) |
| How did we measure forgetting? | [Evaluation protocol](docs/FINAL_EVALUATION_PROTOCOL.md) and [Colab runbook](docs/FINAL_EVALUATION_RUNBOOK.md) |
| How does the demo work? | [Local Docker Compose, FastAPI and Next.js design](docs/DECISIONS.md). [Launch guide](demo/README.md). |

## Code map

- [ResNet-18](src/forget_me/models/resnet.py) and [training](src/forget_me/training/train.py) implement the model and baselines.
- [Unlearning methods](src/forget_me/unlearning/methods.py), [pilot](scripts/tune_p25_s0.py) and [matrix](scripts/run_matrix.py) implement the experiments.
- [Evaluation runner](scripts/evaluate_runs.py), [metrics](src/forget_me/evaluation/final_metrics.py) and [reports](src/forget_me/final_reports.py) handle the final analysis.

## Local verification

From an installed checkout, run the three synthetic CPU suites without images, weights or Drive access.

```bash
python -m pytest -q tests/test_final_eval_metrics.py tests/test_final_eval_runner.py tests/test_final_reports.py -o addopts=""
```

A source archive supports source review and synthetic verification. Official evaluation requires Git history, the approved tag and private inputs.

## Setup

Python 3.12 or 3.13 (the pinned set was resolved on 3.13 / Linux). The instructions below cover local development. For L4, follow the runbook and [Colab profile](requirements-colab-l4.txt).

```bash
git clone https://github.com/yousseffsanafawy/Machine-Unlearning.git Forget-Me
cd Forget-Me

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
pip install -e .

pytest -q
ruff check .
```

> The `.venv` in this workspace was created with `uv`, which does not install `pip`.
> If `pip: command not found` appears, use `uv pip install -r requirements.txt` and
> `uv pip install -e .` instead (or recreate the venv with `python -m venv`).

## Rules for everyone working in this repo

- Never commit raw images, embeddings, checkpoints or weights (`.gitignore` enforces it).
- No new dependency without asking.
- Never type a result by hand: every number in a table, the demo or the report comes from a saved run file.
- Never overwrite a finished run. A changed config or commit gets a new run ID.
- Test images are read only by `scripts/evaluate_runs.py` (SPRINTS §1.3). No other code may load them.
- Stop at every HUMAN GATE and wait for written approval before continuing.
- One sprint at a time, in order.

## Data

LFW is downloaded locally by scikit-learn (`fetch_lfw_people(data_home="data/raw", funneled=True,
download_if_missing=True)`). Raw images and downloaded archives stay local and are git-ignored.
Public repositories contain code and permitted metadata only (pseudonymous IDs such as `P00`–`P61`).

## Sprints

Sprint 0 scaffold → 1 LFW audit and splits → 2 Original/Retrain + validation metrics →
3 unlearning methods and pilot → 4 full matrix and final evaluation → 5 demo, report, presentation.
Full task lists, acceptance checks and the time-cut order are in `SPRINTS.md`.
