# Limitations

- **Selection.** Only five identities were studied. P25 and seed 0 informed tuning. The retained cohorts overlap, and three seeds do not give fifteen independent identities.
- **Data.** LFW is imbalanced and restricted to identities with enough examples. There are 10–29 target test images per request. One prediction can shift a target-level rate substantially.
- **Reference.** Retrain excludes the target during downstream training. ImageNet pretraining remains shared. Its 61-way head cannot emit the removed class. A zero target rate is structural for this reference.
- **Representation.** A linear probe measures recoverability under its own fitting budget. Centered kernel alignment describes retained representation geometry. Neither certifies removal of a person.
- **Privacy.** Membership inference uses a single confidence-based attack calibrated on retained cohorts. Signed advantage may be negative. Failure of one attack does not imply a privacy guarantee. Retrain membership labels describe the original split.
- **Cost.** Training compute excludes provisioning and presentation latency. Comparisons assume Original already exists. Results are specific to the recorded L4 configuration.
- **Demo.** The comparison view replays saved measurements. Live predictions require separately supplied private weights and a validation example. No test or probe image is used for presentation. The demo does not perform a new deletion request during the talk.
- **Future experiments.** Pre-register additional targets, mask densities and attacks on a new evaluation protocol. Do not tune against the published test scores.
