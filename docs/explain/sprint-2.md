# Original and Retrain baselines

### Why train two models?

[Original](../../scripts/train_original.py) starts from ImageNet weights and learns all 62 labels. [Retrain](../../scripts/train_retrained.py) starts independently from the pretrained initialization and learns 61 labels after excluding the requested identity. It represents the behavior we want to approximate under this training protocol.

### Why map the outputs back to public IDs?

Removing a class shifts the remaining classifier indices. Decode both heads to the same public IDs before comparing predictions. A zero target prediction rate is structural for Retrain. Its predictions may still consistently map target images to a retained class.

### Why run fresh baselines during Experiment 02?

The [early pilot](../gpu_pilot_report.md) established feasibility. Consistent timing in the main campaign required fresh runs under the same measurement rules. Every method starts from the corresponding seed's Original. See the [matrix overview](sprint-4.md).
