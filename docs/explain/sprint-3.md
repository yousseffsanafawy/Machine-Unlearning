# Sprint 3 — Unlearning and pilot selection

> The pilot is complete. See the [selected settings](../../configs/unlearning/README.md) and [multi-seed follow-up](sprint-4.md).

The [validation pilot](../../results/01_p25_seed0_validation/README.md)
compared three updates to the same Original checkpoint. Fine-tuning used
retained images only. Random Labeling and SalUn used identical wrong labels
on target training images, followed by correct labels on retained images.
SalUn restricted the parameter updates using a mask built from gradients
on correctly labeled target training images.

### Why did we share settings between Random Labeling and SalUn?

Sharing the starting weights, data order, wrong labels, learning rate and
training duration isolates the effect of applying the mask.

### Why not choose the largest retained macro-F1?

The pilot also measured target recognition and how often the model rejected
target images compared with Retrain. A checkpoint can recognize the remaining
identities well while rejecting far more target images than Retrain does.

### What did Human Gate 2 approve?

The [training configurations](../../configs/unlearning/README.md) carry the
selected settings into new targets and seeds. The models still learn new
weights in each run. The pilot offers no guarantee about a new target or
about residual identity information. The held-out test evaluation remains
separate.
