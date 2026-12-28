# Training matrix and final evaluation

### How do 63 models yield 75 rows?

Each seed has one Original and four target-specific models for each of five deletion requests. Original produces five comparisons from one pass. Three seeds give 63 distinct jobs and 75 comparisons. The [validation snapshot](../../results/02_multi_seed_validation/README.md) is complete.

### What can survive a reduction in target predictions?

The classifier may stop naming a target while the frozen features still separate that identity. A linear probe fits a binary classifier on the reserved probe partition. Linear centered kernel alignment (CKA) compares the geometry of retained features to Retrain. Membership inference uses confidence to distinguish target training images from unseen target images. For Retrain those groups describe the Original split. None of these measurements alone establishes erasure.

### What remains after automated testing?

The CPU tests exercised synthetic cases. After freeze and authorization, [Colab](../FINAL_EVALUATION_RUNBOOK.md) evaluates the stored models on 602 distinct held-out images. Review counts, missing values, reference differences, uncertainty and timing before interpreting the [metrics](../FINAL_EVALUATION_PROTOCOL.md). No test score can change the chosen settings.
