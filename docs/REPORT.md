# Identity-level machine unlearning for face recognition

## Question and design

A deletion request asks the model to forget one identity while retaining useful behavior for everyone else. A separately trained reference estimates how the system behaves when that identity never enters downstream training. We compare observable behavior, representation similarity, residual recoverability and cost.

The audited LFW subset contains 3,023 images of 62 identities. The deterministic split reserves 1,823 images for training, 299 for validation, 299 for fitting a linear probe and 602 for the final test. Five deletion targets were fixed before tuning. [Protocol and duplicate handling](DATA_PROTOCOL.md).

ResNet-18 starts from ImageNet weights. Original learns 62 labels. Retrain starts independently with 61. The three updates start independently from the same Original within each seed. Fine-tuning trains only on retained examples. Random Labeling assigns fixed incorrect labels to target examples and also processes retained examples. SalUn ranks weights using correct-label gradients on target training images, then restricts the randomized-label update to a global 50% mask. Saliency estimates sensitivity, not exclusive ownership of identity information.

## Selection and evaluation

The [validation pilot](../results/01_p25_seed0_validation/README.md) used P25 and seed 0 to select a learning rate of 0.01 and durations of five, three and three epochs respectively. The [main matrix](../results/02_multi_seed_validation/README.md) used three training seeds. Each seed contributes one shared Original and four target-specific models per request. That yields 63 checkpoints and 75 paired comparison rows. Test extraction was reused across the five Original comparisons.

[Official test tables and definitions](../results/03_final_evaluation/README.md) · [Evaluation protocol](FINAL_EVALUATION_PROTOCOL.md)

## Findings

Fine-tuning retained the highest Macro-F1 (92.55%) and still recognized the target in 5.13% of cases on average. Both Random Labeling and SalUn had zero accepted target predictions. SalUn preserved 89.83% retained Macro-F1 versus 87.25% for Random Labeling. The 2.58 percentage point difference is descriptive. The experiment did not establish statistical superiority.

The representation test changes the interpretation. SalUn achieved 90.33% target-versus-rest probe balanced accuracy compared with 76.17% for Retrain. Under this probe the target remained distinguishable. Even Retrain can encode visual similarities that help separate a person it never saw in downstream training. The [probe figure](../results/03_final_evaluation/graphs/04_linear_probe_representation_leakage.png) shows why a zero prediction rate alone is insufficient.

SalUn averaged 7.22 seconds of update compute versus 34.76 seconds for Retrain on the campaign hardware. This comparison assumes a trained Original is already available. [Timing breakdown](../results/03_final_evaluation/timing_summary.csv).

## Conclusion

The methods offer different trade-offs between utility, target suppression and compute. The [limitations](LIMITATIONS.md) constrain any privacy claim. The [interactive demo](../demo/README.md) lets the audience compare the same targets across methods.
