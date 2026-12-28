# Forget Me

**Identity-level machine unlearning for face recognition**

[Final report (PDF)](Report.pdf) · [Presentation (PowerPoint)](Machine-Unlearning.pptx) · [Test results](results/03_final_evaluation/README.md) · [Interactive demo](demo/README.md)

A person asks to be removed from a face recognition system. Deleting their photos leaves the trained model unchanged. Can we update the model quickly, keep recognizing everyone else, and tell whether it still carries information about that person?

We tested three ways to update a ResNet-18 classifier. **SalUn stopped accepting the target identity on every held-out example, yet a separate classifier could still distinguish that person with 90.33% balanced accuracy.** The difference between those two measurements is the central finding of this study.

## What happened to the forgotten faces?

The original model ranked the target first on 91.71% of target images on average. After SalUn, that fell to 3.21%. None of those remaining predictions cleared the confidence threshold.

So where did the faces go? On average, the system rejected 55.15% as unknown and accepted **44.85% under someone else's name**. For P05, the wrong-name rate reached 60%. In an access-control system, that distinction matters.

[![SalUn decisions for five deletion targets. The mean was 55.15% rejected and 44.85% assigned another identity.](docs/figures/salun-outcomes.png)](docs/figures/salun-outcomes.png)

For each model and target, we set the acceptance threshold at the fifth percentile of maximum confidence on retained validation images. This kept roughly 95% of those images eligible for a prediction. We fixed the threshold before testing. [See the decision rules](docs/FINAL_EVALUATION_PROTOCOL.md).

## What did each method preserve?

We used **Retrain** as the reference. It starts independently from ImageNet weights and learns only the other 61 identities. Its output layer cannot name the target. The three updates start from the same 62-class **Original** model for each seed.

| Model | Accepted target matches | Retained macro F1 | Probe balanced accuracy | Mean compute |
|---|---:|---:|---:|---:|
| Original | 89.73% | 91.19% | 94.17% | 36.24 s |
| Retrain | 0.00% | 91.25% | 76.17% | 34.76 s |
| Fine-tuning | 5.13% | 92.55% | 94.05% | 11.12 s |
| Random labeling | 0.00% | 87.25% | 91.04% | 6.86 s |
| SalUn | 0.00% | 89.83% | 90.33% | 7.22 s |

- **Fine-tuning** trained only on retained images. It preserved the highest macro F1 but still accepted some target matches.
- **Random labeling** assigned fixed wrong labels to target images and continued training on retained images. It was the fastest update.
- **SalUn** used the same labels and training schedule as random labeling. It restricted updates to the 50% of weights with the largest absolute gradients on correctly labeled target images. Among the two updates with zero accepted matches, it preserved the higher macro F1.

SalUn used **79% less compute time** than retraining on the NVIDIA L4, including mask construction. That comparison assumes the original model is already available. The [source table](results/03_final_evaluation/across_seeds_summary.csv) reports means and standard deviations across three seeds.

### Where did the classifier make mistakes?

The diagonal shows correct predictions for retained people. Each row is a true identity and each column is the model's first choice **before rejection**. Darker cells indicate a larger share of that row. Select the matrix to inspect individual identities.

[![SalUn confusion matrix for retained identities, normalized by true identity across 15 runs](docs/figures/salun-matrix.png)](docs/figures/salun-matrix.png)

Across 15 SalUn runs, the model made **8,136 correct predictions out of 8,793** (92.53% pooled accuracy). The same images appear in multiple runs. This count weights each prediction equally, while macro F1 gives each retained person equal weight. [Download the matrix counts](results/03_final_evaluation/confusion_matrices/confusion_salun_aggregate.csv).

## Could the model still distinguish the person?

We froze the network and trained a separate logistic regression on its 512 features. This **linear probe** learned to distinguish the target from everyone else using a reserved set of images. We then evaluated it on unseen faces.

The probe scored **90.33% with SalUn** and **76.17% with Retrain**. Even Retrain can separate faces through general visual features. A strong probe shows that identity information remains accessible, but cannot establish which images the model memorized.

A second test asked whether confidence could distinguish target training photos from unseen photos. The membership inference attack's area under the ROC curve fell from 0.785 to 0.608, where 0.5 represents chance ranking. One attack, five targets and 10 to 29 test images per target limit the conclusions. **These results do not establish complete erasure.**

[Probe results](results/03_final_evaluation/graphs/04_linear_probe_representation_leakage.png) · [Membership inference](results/03_final_evaluation/graphs/05_membership_inference_exploratory.png) · [Study limitations](docs/LIMITATIONS.md)

## How we ran the study

1. **Split the data.** We used 3,023 images of 62 people from Labeled Faces in the Wild. A [fixed split](docs/DATA_PROTOCOL.md) reserved 1,823 images for training, 299 for validation, 299 for the probe and 602 for testing.
2. **Choose settings on validation data.** The [P25 pilot](results/01_p25_seed0_validation/README.md) produced 36 checkpoints from nine trials. We [fixed the settings](configs/unlearning/README.md) before expanding the study.
3. **Repeat each deletion independently.** We removed P25, P21, P24, P05 and P58 one at a time with seeds 0, 1 and 2. Each seed shared one Original across five targets, giving [63 checkpoints and 75 evaluations](results/03_final_evaluation/results.csv).
4. **Compare the models.** We averaged targets equally within each seed, then averaged the three seeds. The seeds reuse the same images. Small differences between methods are descriptive.

## Explore the results locally

From the repository root with Docker running, start the Next.js interface and FastAPI backend.

```sh
docker compose up -d --build --wait
```

Open [Forget Me](http://127.0.0.1:3000) and select **P25**, **seed 0** and **SalUn**. Use **Experiment** for a single deletion and **Results** for comparisons. The default demo reads saved measurements. [Optional CPU inference](demo/backend/README.md) requires private validation images and checkpoints.

## Reproduce and inspect the research

[Evaluation protocol](docs/FINAL_EVALUATION_PROTOCOL.md) · [Colab runbook](docs/FINAL_EVALUATION_RUNBOOK.md) · [L4 dependencies](requirements-colab-l4.txt) · [Team handoff](docs/PROJECT_HANDOFF.md)

- [ResNet-18](src/forget_me/models/resnet.py) and [training](src/forget_me/training/train.py) implement the model and baselines.
- [Unlearning methods](src/forget_me/unlearning/methods.py), [pilot](scripts/tune_p25_s0.py) and [matrix](scripts/run_matrix.py) implement the experiments.
- [Evaluation runner](scripts/evaluate_runs.py), [metrics](src/forget_me/evaluation/final_metrics.py) and [reports](src/forget_me/final_reports.py) handle the final analysis.

<details>
<summary>Development setup and CPU verification</summary>

Use Python 3.12 or 3.13. The pinned dependencies were resolved on Python 3.13 under Linux.

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS
# source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q tests/test_final_eval_metrics.py tests/test_final_eval_runner.py tests/test_final_reports.py -o addopts=""
```

These synthetic tests require no images, weights or Drive access. Official evaluation requires the approved Git revision and private inputs. The test set is closed. Use the saved reports for analysis.

</details>

<details>
<summary>Data handling and contribution rules</summary>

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

[Research plan](PLAN.md) · [Sprint specifications](SPRINTS.md) · [Progress log](PROGRESS.md)

</details>
