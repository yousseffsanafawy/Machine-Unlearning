# Human Gate 2 — approved training settings

The project owner approved the [P25 seed-0 validation pilot](../../results/01_p25_seed0_validation/README.md)
and its three selections. These files define the primary Experiment 02 protocol.

- [Fine-tuning](fine_tuning.yaml) uses only retained training images.
- [Random Labeling](rl.yaml) and [SalUn](salun.yaml) share the learning rate,
  duration and one fixed wrong-label file per target and seed. Each epoch
  processes the relabeled target batches first, followed by retained batches.
- SalUn computes one global mask from true-label target training gradients,
  including the head. A null mask means unrestricted updates.

Each trial starts independently from the same seed's Original with its
62-way head. Use cross-entropy, a constant learning rate, seeded loaders
and strict determinism. Save the model at the specified final epoch.
The target-specific 61-way Retrain is a reference only.

## Scope

Keep the [split and targets](../../data/splits/targets.json) fixed. Expand across
targets with seed 0, then repeat with seeds 1 and 2 using the
[baseline protocol](../model/resnet18.yaml). Record the resolved settings and
their hashes per run. The pilot script remains a grid search for reproduction.
The [matrix runner](../../scripts/run_matrix.py) used these fixed settings for [Experiment 02](../../results/02_multi_seed_validation/README.md) without selecting
new epochs per target. Recalibrate the rejection threshold per checkpoint on
retained validation images as specified in [SPRINTS.md](../../SPRINTS.md).

Phase 2 covers all experiments, including any separately approved mask-density
study. Keep that study separate from the primary protocol. Phase 3 covers final
evaluation after the independent `eval-frozen` review. Gate 2 does not grant
access to test images.

## Evidence

The selected rows in [validation.csv](../../results/01_p25_seed0_validation/validation.csv)
allow verification without private checkpoints. The original selection file has
SHA-256 `71e7c789c13b3b80c104019046d8c402c7938a5a7c0cb04d08becf4693ca65a1`.
Document protocol changes in [DEVIATIONS.md](../../docs/DEVIATIONS.md) and
repeat affected runs.
