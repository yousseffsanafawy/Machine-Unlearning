# Forget Me demo API

The default backend serves reviewed aggregate files without PyTorch, a GPU, cloud access or a private dataset. Run Compose from the repository root. For local development from this directory, use a dedicated Python 3.12+ environment.

```sh
python -m pip install -r requirements-test.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
python -m pytest -q test_api.py
```

The CPU test requires PyTorch, torchvision and Pillow. It uses synthetic fixtures and skips when the optional model packages are absent. The other tests exercise real public CSVs and graphs.

## Routes

| Route | Purpose |
| --- | --- |
| GET /api/health | API process health. Report integrity is checked separately per request. |
| GET /api/results?partition=test | Official 75 rows, five summary rows, graph URLs, training and evaluation revisions, and available live choices. |
| GET /api/results?partition=validation | Separate experiment 02 snapshot. No live choices. |
| GET /api/graphs/{partition}/{name} | A PNG listed in the verified response. |
| POST /api/infer | One CPU prediction pair for an exact selection from `samples`. |

The server verifies the reviewed test manifest and its 24 artifact digests. Validation exports have their own digest list. Keep original bytes for official CSVs. Unavailable or changed reports return 503. Unknown choices return 404, invalid fields return 422, and simultaneous CPU requests return 409.

## Optional CPU mode

Build with `LIVE_CPU=1` and mount a dedicated, trusted folder at `/private` read-only. The Compose variable `DEMO_PRIVATE_DIR` points to that folder. Native execution also accepts `PRIVATE_ROOT`. Supply only the files needed for a chosen pair. Example for seed 0, target P25 and SalUn:

```text
samples/P25.jpg
seed_0/run_manifest.json
seed_0/runs/original_s0/attempt_0001/model.pt
seed_0/runs/salun_P25_s0/attempt_0001/model.pt
```

Use an operator-approved **validation** image of the selected public ID, in its original aligned 250 × 250 JPEG format. The operator must verify sample provenance before provisioning. Do not mount test, probe or other private research files. Use the original campaign manifest and exact checkpoint bytes. A missing or unrecognized manifest disables the corresponding choices. The server checks each checkpoint digest before loading its state dictionary in weights-only mode. No external upload or arbitrary path is accepted.

An example request is `{"id":"P25","target":"P25","seed":0,"method":"salun"}`. The response compares Original with the selected stored model and returns public predictions, maximum softmax confidence, target score, frozen per-run threshold and run IDs. A confidence below the exported threshold is labeled Unknown. Retrain lacks the target output, so its target score is null. Elapsed time includes image preparation, weight loading and both CPU predictions.

Live mode performs inference with precomputed weights. This API does not launch training or SalUn updates. The single-example demonstration provides no additional held-out evaluation evidence.
