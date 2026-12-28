# Forget Me | Presentation runbook

Start Docker Desktop. From the repository root, provision the two services once with an Internet connection.

```sh
docker compose up -d --build --wait
```

Open [Forget Me](http://127.0.0.1:3000). The browser connects to Next.js on loopback. The server forwards approved requests to FastAPI over the Compose network. No Colab session is needed. All charts and measured values come from the mounted research exports. Fonts are bundled in the frontend.

For the rehearsal or presentation, reuse the built images.

```sh
docker compose up -d --no-build --pull never --wait
docker compose ps
python demo/smoke.py
```

Use `docker compose logs --tail 50` for diagnosis and `docker compose stop` to stop the presentation. Set DEMO_PORT in a local .env file if port 3000 is occupied. Private files belong only in the ignored demo/private directory. See the [backend guide](backend/README.md) for optional live CPU inference. The default build supports all comparisons without model weights.

## Three-minute walkthrough

1. **Question, 20 seconds.** A face classifier has learned 62 identities. A person asks to be forgotten. How close can a fast update get to a model trained without them?
2. **Experiment, 50 seconds.** Start with P25, seed 0 and SalUn. Point out the target and retained sample counts. Compare Original, the update and Retrain. Change the method and explain why retained Macro-F1 matters. The portrait is an illustration. The measured rates describe cohorts.
3. **Evidence, 60 seconds.** Open Results with Official test selected. Compare retained Macro-F1, target recognition and probe balanced accuracy. The same method can suppress the output label while leaving features that a new classifier can use. Show the official figures and the scale of variation across seeds.
4. **Cost and limits, 35 seconds.** Compare compute time with Retrain. Explain that compute and elapsed time differ. Switch to Validation to demonstrate how the selection stage is separated from the final test. Return to Official test.
5. **Conclusion, 15 seconds.** The methods change classifier behavior at lower update cost. None of the measurements establishes complete erasure.

When an approved sample is available, live inference compares two stored models on a validation image. Explain that unlearning took place earlier. Training during the presentation is disabled. Never substitute an example prediction for a test metric.

If the presentation machine cannot start Docker, open the [results summary](../results/03_final_evaluation/README.md) and the seven [saved figures](../results/03_final_evaluation/graphs/) directly. No private inputs are required.

## Team handoff

Read the [research report](../docs/REPORT.md), [limitations](../docs/LIMITATIONS.md) and [discussion guide](../docs/explain/QA.md). The demo cannot open or modify the evaluation campaign. Official CSVs and figures must remain byte-identical to their manifest.
## Verified presentation configuration

The presentation machine uses a private local .env with LIVE_CPU=1. On Windows, double-click Start-Demo.cmd after Docker Desktop starts. The shortcut uses the previously built images on the default port. If using a custom port, open the configured address manually.

Choose Official test, Experiment, P25, seed 0, SalUn, then Run inference. This button uses a separate **validation** sample even while the comparison panel displays the official test cohort. Read the target score separately from the highest class confidence. If the predicted label changes to another known identity above the threshold, call it misclassification. Only a prediction below the acceptance threshold is reported as Unknown.

On another machine the public source package runs in precomputed mode until an authorized operator provides the private assets described in the backend guide, sets LIVE_CPU=1 in the root .env and rebuilds. Never distribute the private folder or include it in a container build.

The following checks exercise the complete public interface and the optional inference path.

```sh
node demo/frontend/smoke.mjs http://127.0.0.1:3000
python demo/smoke.py --live
```
