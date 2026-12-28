# Forget Me oral defense

**Opening statement.** We studied whether a face classifier can stop recognizing one identity while preserving its performance on the other 61. SalUn reduced accepted target recognition from 89.73% to zero and retained 89.83% Macro-F1. A separate linear classifier still identified the target from frozen features with 90.33% balanced accuracy. The evidence supports a change in classifier behavior and leaves complete erasure unproven.

## Study design

**What did we evaluate?** We used an ImageNet-initialized ResNet-18 on 3,023 LFW images from 62 identities. The fixed split contains 1,823 training, 299 validation, 299 probe and 602 test images. Each deletion request concerns one identity. All other identities form the retained group.

**How were the targets selected?** We excluded the largest identity from the 12 identities with at least 50 images, then sampled five of the remaining 11 without replacement using seed 42. The public IDs are P25, P21, P24, P05 and P58. This selection limits generalization to rare identities and the excluded largest class.

**Why are there 75 comparisons and 63 checkpoints?** Each of three training seeds has one Original shared across five targets and four additional checkpoints per target. This gives 21 checkpoints per seed. Evaluating all five methods on each target gives 25 comparison rows per seed. Every checkpoint uses the same 602 distinct test images.

**How did we prevent test leakage?** We selected update settings on the P25 seed 0 validation pilot. We calibrated rejection on retained validation images and fitted the probe on its own partition. We froze these choices before the official test evaluation. The demo reads the saved reports.

## Method differences

**What is the reference?** Original learns all 62 classes. Retrain starts independently from the same ImageNet initialization protocol and trains on the 61 retained identities. Both use a 15-epoch schedule with checkpoint selection by validation Macro-F1. Retrain provides a practical comparison for training without the target.

**How do the three updates differ?** Each starts from the same Original checkpoint for its seed and keeps all 62 outputs.

- **Fine-tuning** continues training on retained images for five epochs.
- **Random Labeling** uses three epochs. Each epoch processes target batches with fixed, seeded incorrect labels, followed by retained batches with correct labels. Each incorrect label is sampled uniformly from the 61 alternatives.
- **SalUn** follows the same three-epoch procedure with the same labels and optimizer. It restricts parameter updates to a saliency mask.

**How does SalUn select parameters?** We accumulate cross-entropy gradients on the target training images with their true labels. We rank the absolute accumulated gradients globally and select the top 50% of parameters, including the classifier head. After each optimizer step, we restore unselected parameters to their Original values. Batch normalization running statistics can still change.

**Why compare SalUn with Random Labeling?** The two methods share the update schedule, label assignments and optimizer. This pairing helps isolate the effect of parameter selection. SalUn preserved 2.59 percentage points more retained Macro-F1 in this experiment. Three seeds support a descriptive comparison.

## Official held-out results

Each value is a mean over five targets within each seed, followed by a mean across three seeds. Compute time counts each unique run once. The membership column reports mean per-target ROC-AUC.

| Method | Retained Macro-F1 | Accepted target | Probe balanced accuracy | Membership ROC-AUC | Compute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 91.19% | 89.73% | 94.17% | 0.785 | 36.24 s |
| Retrain | 91.25% | 0.00% | 76.17% | 0.544 | 34.76 s |
| Fine-tuning | 92.55% | 5.13% | 94.05% | 0.536 | 11.12 s |
| Random Labeling | 87.25% | 0.00% | 91.04% | 0.624 | 6.86 s |
| SalUn | 89.83% | 0.00% | 90.33% | 0.608 | 7.22 s |

**What counts as recognition?** For each model and target, we set the rejection threshold at the fifth percentile of maximum softmax confidence on retained validation images. A test image below the threshold is Unknown. An accepted image counts as recognized only when its top prediction is the target. An accepted wrong identity is a separate outcome.

**Does zero recognition imply rejection?** SalUn rejected 55.15% of target images and accepted 44.85% as other identities on average. For P25 at seed 0, eight of 11 target images were rejected and three were assigned to other identities. One rejected image had the target as its raw top prediction.

**Why is Retrain's target score unavailable?** Retrain has no output for that class. Its accepted target count is structurally zero. The target probability and raw target top-1 rate are undefined.

**How do we measure retention?** We compute F1 from raw predictions before rejection and average equally over the 61 retained identities. A retained image predicted as the target is an error. Each identity contributes equally regardless of its image count.

**How do we compare representations?** Linear centered kernel alignment compares the geometry of paired retained features with Retrain. SalUn scored 0.836, and Retrain's self-comparison scored 1. Retained prediction agreement compares top choices after aligning the output classes and removing the target column. Both metrics describe similarity on retained images.

**What does the probe reveal?** We fit a class-balanced logistic regression on standardized 512-dimensional frozen features from the probe split. On test images, balanced accuracy averages target and retained recall. Chance is 50%. SalUn's 90.33% shows that information useful for identifying the target persists. Even Retrain reached 76.17%, consistent with features that generalize to unseen identities.

**What does membership inference measure?** We use maximum softmax confidence to rank target training images against target test images. AUC of 0.5 indicates chance ranking. We calibrate a separate decision threshold on retained training and validation scores. For Retrain, the two target cohorts refer to the original split because neither trained that model. This exploratory attack has limited power to establish privacy.

**Which method performed best?** Fine-tuning had the highest retained Macro-F1 and still recognized 5.13% of target images. Among the two updates with zero accepted recognition, SalUn retained more utility and Random Labeling used less compute. The choice depends on the desired outcome and the risk of assigning another identity.

**How much faster was SalUn?** The mean paired compute speedup over Retrain was 4.81× on an NVIDIA L4. SalUn's 7.22 seconds include about 0.075 seconds of mask construction. These synchronized compute measurements exclude end-to-end overhead. The demo reports CPU inference time separately.

**What limits the conclusions?** Target groups are small, seeds reuse the same split and the retained groups overlap. Standard deviations describe variation across three seed means. A single linear probe and a confidence-based attack leave other ways of recovering information untested. The experiment covers individual deletion requests on this selected subset.

## Demo and 60-minute rehearsal

**What runs live?** The comparison charts use verified precomputed exports. When an approved local sample and checkpoint pair are available, the CPU runs both predictions on the same sample. The update was computed earlier. A single example illustrates the interface. The held-out report supplies the evidence.

| Minutes | Student A | Student B |
| --- | --- | --- |
| 0–10 | Rehearse the opening, split and checkpoint count. | Check the local UI, test partition and availability of live inference. |
| 10–20 | Explain all five methods and the mask. | Challenge the choice of Retrain and the matched Random Labeling control. |
| 20–30 | Demonstrate P25, seed 0, SalUn and the three outcomes. | Explain the threshold and distinguish the example from the aggregate. |
| 30–40 | Ask about membership, probe accuracy and privacy. | Explain the metrics and their limitations using the held-out table. |
| 40–50 | Practice the saved-results route with live inference unavailable. | Explain timing, provenance and the validation versus test distinction. |
| 50–60 | Answer two unexpected questions in under 45 seconds each. | Answer two questions, then jointly rehearse the final conclusion. |

[Official results](../../results/03_final_evaluation/README.md) · [Evaluation protocol](../FINAL_EVALUATION_PROTOCOL.md) · [Data protocol](../DATA_PROTOCOL.md) · [Update implementation](../../src/forget_me/unlearning/methods.py)
