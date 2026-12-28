# Architecture decisions | Forget Me

## D-006 · Local interactive demo

**Implemented for local presentation.** The team selected Docker Compose, FastAPI and Next.js. This supersedes the earlier Gradio delivery plan. See the [launch guide](../demo/README.md).

The audience should be able to compare a model before and after an identity deletion request and inspect the broader evidence. The local design keeps private inputs on the presentation machine. It adds a frontend build and service integration work. A rehearsal on the actual CPU laptop is essential.

| Component | Responsibility |
|---|---|
| Next.js frontend | Experiment and Results views, target and seed selectors, confidence and comparison charts, clear loading and unavailable states |
| FastAPI backend | Validate public IDs and approved run choices, load matching PyTorch models on demand, run inference, read verified aggregates and report job progress |
| Docker Compose | Start the two services locally. Expose the browser entry point on loopback and use an internal service connection for the API. |
| Private storage | Mount checkpoints, demo samples and verified reports read-only. Use a separate disposable workspace for live updates. Never bake personal data into container images. |

### Interaction contract

1. Select a public target, seed and method. List only available combinations. Show revision, source run and method. Never expose a private filename or identity.
2. **Live inference** compares a demo-safe sample on Original and a stored updated checkpoint. State that the predictions are live and the update was precomputed. Never use the reserved test or probe images as demo inputs.
3. **SalUn updates are precomputed.** Training stays on Colab. The local machine runs paired inference only. A live update would require a full approved training pack and a representative timing benchmark. It is outside this release.
4. **Results** reads approved exports. Keep validation and official test measurements separate. Display `Not run` or `Unavailable` with a reason. Never substitute synthetic measurements or hand-entered values.
5. Rehearse startup without Internet after provisioning, stale or missing files, failure during inference and fallback behavior. Verify original file hashes remain unchanged. Keep demo dependencies separate from the evaluation environment.

### Scope

A public endpoint, remote image upload, database and second API server are outside the selected design. The demo runs independently of Colab. See the [API contract](../demo/backend/README.md).

## D-007 · Separate training, evaluation and delivery

Training artifacts belong to the immutable Phase 2 revision. Final evaluation uses a distinct reviewed evaluator revision, a campaign identifier and one persistent writer per seed. A confirmed test pass is reused from the verified cache. An ambiguous interruption requires review. The reporting process only consumes saved records.

Demo development uses an isolated checkout after the evaluation freeze. It cannot change the evaluator tag, write into either research campaign or use demonstration outputs as research evidence. See the [handoff](PROJECT_HANDOFF.md), [protocol](FINAL_EVALUATION_PROTOCOL.md) and [decision history](DEVIATIONS.md).
