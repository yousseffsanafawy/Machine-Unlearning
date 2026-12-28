"""Read-only demo API. Never access the research data loader or run evaluation."""

import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from inference import Choice, available_samples, predict_pair

app = FastAPI(title="Forget Me", docs_url=None, redoc_url=None)
Partition = Literal["test", "validation"]
RESULTS = Path(os.getenv("RESULTS_ROOT", Path(__file__).resolve().parent / "../../results"))
TRAINING = "e99e993b4a5fec759bf3af3d65cc3c7362fd6aca"
METHODS = ("original", "retrain", "fine_tuning", "rl", "salun")
TARGETS = ("P25", "P21", "P24", "P05", "P58")
EXPECTED = set(itertools.product(range(3), TARGETS, METHODS))
# Pin the reviewed manifest and the validation assets that predate signed-off reporting.
TEST_DIGEST = "657738b60f161e2b697fa802062b6ce494a4c9e44654a1f14dcbd7995824fc0f"
VALIDATION = {
    "validation_across_seeds_summary.csv": (
        "c2430ad06029cf71e82098f4c5a25b70866341bdc0b487f1501f9700439f9df3"
    ),
    "validation_by_target_seed.csv": (
        "18d287862936a1e4eb2c85497f1ea9dc982db44854a31e15a88a5dae127f465e"
    ),
    "graphs/across_seeds_metrics_mean_std.png": (
        "a3a84060a1d0672049a341b93245f2631230ddd8d8ea9ba1506a69d4e21979bc"
    ),
    "graphs/by_target_seed_forgetting_retention.png": (
        "67f9751b8b117ad0747adc13bd18864bd70d6069bfbf0b20e8cf1733193f9f02"
    ),
    "graphs/by_target_seed_rejection_other_agreement.png": (
        "00a16589d451fa47f58579ce42b3c298c624ea6c67dd989dbaa934137809b7d1"
    ),
    "graphs/timing_provenance_comparison.png": (
        "375c80abd768ed62f2c8283d70f635c64d505f265262c68b2ff10605ef0e9340"
    ),
}


@app.exception_handler(RequestValidationError)
async def invalid_selection(_request, _error):
    return JSONResponse(status_code=422, content={"detail": "Invalid demo selection."})


def verified(root: Path, name: str, digest: str, normalize=False) -> bytes:
    path = root / name
    if path.resolve() != root.resolve() / name:
        raise ValueError("Invalid report location")
    contents = path.read_bytes()
    if normalize:
        contents = contents.replace(b"\r\n", b"\n")
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError("Digest mismatch")
    return contents


def scalar(value):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    if value.isdecimal():
        return int(value)
    try:
        number = float(value)
    except ValueError:
        return value
    if not math.isfinite(number):
        raise ValueError("Invalid number")
    return number


def table(contents):
    return [
        {k: scalar(v) for k, v in row.items()}
        for row in csv.DictReader(io.StringIO(contents.decode("utf-8-sig")))
    ]


def report(partition):
    try:
        if partition == "test":
            root = RESULTS / "03_final_evaluation"
            meta = json.loads(verified(root, "report_manifest.json", TEST_DIGEST, True))
            digests = meta["artifact_sha256"]
            campaign = meta["eval_campaign_id"]
            revision = meta["eval_commit"]
            data, summary = "results.csv", "across_seeds_summary.csv"
        else:
            root = RESULTS / "02_multi_seed_validation"
            digests = VALIDATION
            campaign = "exp02_e99e993_20261227_01"
            revision = None
            data = "validation_by_target_seed.csv"
            summary = "validation_across_seeds_summary.csv"
        assets = {
            name: verified(root, name, digest, partition == "validation" and name.endswith(".csv"))
            for name, digest in digests.items()
        }
        rows = table(assets[data])
        means = table(assets[summary])
        if (
            len(rows) != len(EXPECTED)
            or {(r["seed"], r["target"], r["method"]) for r in rows} != EXPECTED
            or any(r["partition"] != partition for r in rows + means)
            or len(means) != len(METHODS)
            or {r["method"] for r in means} != set(METHODS)
        ):
            raise ValueError("Incomplete matrix")
        plots = {k[7:]: v for k, v in assets.items() if k.startswith("graphs/")}
        payload = {
            "partition": partition,
            "campaign_id": campaign,
            "training_commit": TRAINING,
            "eval_commit": revision,
            "rows": rows,
            "summary": means,
            "graphs": [
                {"name": name, "url": f"/api/graphs/{partition}/{name}"} for name in sorted(plots)
            ],
        }
        return payload, plots
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        raise HTTPException(503, f"Verified {partition} exports unavailable.") from exc


@app.get("/api/health")
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/results")
def results(partition: Partition = "test"):
    payload, _ = report(partition)
    samples = available_samples(payload["rows"]) if partition == "test" else []
    return {**payload, "live": bool(samples), "samples": samples}


@app.get("/api/graphs/{partition}/{name}")
def graph(partition: Partition, name: str):
    _, plots = report(partition)
    if name not in plots:
        raise HTTPException(404, "Unknown graph.")
    return Response(
        plots[name], media_type="image/png", headers={"X-Content-Type-Options": "nosniff"}
    )


@app.post("/api/infer")
def infer(choice: Choice):
    payload, _ = report("test")
    return predict_pair(choice, payload["rows"])
