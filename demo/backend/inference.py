"""Optional CPU inference on operator-approved, read-only samples and frozen weights."""

import hashlib
import io
import json
import os
import threading
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

# Exact phase 2 run_manifest.json byte digests from final_inputs.CLOSURE.
MANIFESTS = (
    "9f9a6f9fedae8247fd08fef150dc35fe3884e355029961c7a6d7c8bd0a7de891",
    "356277180e1dcd4033d2814c4f8ca0382e3fc765c393ae75643880e53445ae89",
    "0cb6f1ba38a8b334a82101d755561dcd83070ea3416c4e6886bcd6281895e7a7",
)
PRIVATE = Path(os.getenv("PRIVATE_ROOT", "/private")).resolve()
CPU_SLOT = threading.Lock()


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern="^P[0-9]{2}$")
    target: Literal["P25", "P21", "P24", "P05", "P58"]
    seed: int = Field(ge=0, le=2)
    method: Literal["fine_tuning", "rl", "salun", "retrain"]


def regular(path):
    return path.is_file() and path.resolve() == path and path.is_relative_to(PRIVATE)


def resources(rows):
    if os.getenv("LIVE_CPU") != "1":
        return {}
    found = {}
    for seed, digest in enumerate(MANIFESTS):
        base = PRIVATE / f"seed_{seed}"
        manifest = base / "run_manifest.json"
        if not regular(manifest):
            continue
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            continue
        for run in json.loads(raw)["runs"]:
            checkpoint = base / run["checkpoint"]
            if regular(checkpoint):
                found[run["run_id"]] = checkpoint, run["checkpoint_sha256"]
    pairs = {}
    originals = {(r["seed"], r["target"]): r for r in rows if r["method"] == "original"}
    for row in rows:
        seed, target, method = row["seed"], row["target"], row["method"]
        if method == "original":
            continue
        original = originals[seed, target]
        sample = PRIVATE / "samples" / (target + ".jpg")
        if regular(sample) and original["run_id"] in found and row["run_id"] in found:
            pairs[seed, target, method] = (
                sample,
                (original, *found[original["run_id"]]),
                (row, *found[row["run_id"]]),
            )
    return pairs


def available_samples(rows):
    try:
        return [
            {"id": target, "target": target, "seed": seed, "method": method}
            for seed, target, method in resources(rows)
        ]
    except OSError:
        return []


def prepare_sample(path):
    from PIL import Image, ImageOps
    from torchvision.transforms.functional import normalize, to_tensor

    # Same evaluation transform as src/forget_me/data/dataset.py.
    with Image.open(path) as image:
        if image.format != "JPEG" or image.size != (250, 250):
            raise ValueError("Expected a 250 x 250 JPEG")
        face = image.convert("RGB").crop((78, 70, 172, 195))
        square = ImageOps.expand(face, border=(15, 0, 16, 0), fill=0)
        values = to_tensor(square.resize((224, 224), Image.Resampling.BILINEAR))
    return normalize(values, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).unsqueeze(0)


def classify(inputs, target, row, checkpoint, digest):
    import torch
    from torchvision.models import resnet18

    raw = checkpoint.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Checkpoint mismatch")
    labels = [f"P{i:02d}" for i in range(62)]
    if row["method"] == "retrain":
        labels.remove(target)
    with torch.inference_mode():
        model = resnet18(weights=None, num_classes=len(labels))
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        probs = model.eval()(inputs)[0].softmax(dim=0)
        if not torch.isfinite(probs).all():
            raise ValueError("Invalid inference")
        confidence = float(probs.max())
        rejected = confidence < row["threshold"]
        return {
            "prediction": "Unknown" if rejected else labels[int(probs.argmax())],
            "confidence": confidence,
            "target_score": float(probs[labels.index(target)]) if target in labels else None,
            "threshold": row["threshold"],
            "run_id": row["run_id"],
        }


def predict_pair(choice, rows):
    if not CPU_SLOT.acquire(blocking=False):
        raise HTTPException(409, "Another live prediction is running.")
    try:
        pair = resources(rows).get((choice.seed, choice.target, choice.method))
        if not pair or choice.id != choice.target:
            raise HTTPException(404, "No approved sample and checkpoint pair for this selection.")
        start = perf_counter()
        sample, original, updated = pair
        inputs = prepare_sample(sample)
        return {
            "original": classify(inputs, choice.target, *original),
            "updated": classify(inputs, choice.target, *updated),
            "elapsed_seconds": perf_counter() - start,
        }
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        raise HTTPException(503, "Live inference unavailable. Check private inputs.") from exc
    finally:
        CPU_SLOT.release()
