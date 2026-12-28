"""Smoke checks against approved public exports and isolated fake CPU fixtures."""

import hashlib
import json
import shutil

import inference
import main
import pytest
from fastapi.testclient import TestClient

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def disable_private_data(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE_CPU", "0")
    monkeypatch.setattr(inference, "PRIVATE", tmp_path.resolve())


@pytest.mark.parametrize(("partition", "size", "plots"), [("test", 602, 7), ("validation", 299, 4)])
def test_real_exports(partition, size, plots):
    response = client.get("/api/results", params={"partition": partition})
    assert response.status_code == 200
    data = response.json()
    assert not data["live"] and not data["samples"]
    assert len(data["rows"]) == 75
    assert len({r["run_id"] for r in data["rows"]}) == 63
    assert len(data["summary"]) == 5
    for row in data["rows"]:
        assert row["partition"] == partition
        assert row["n_retain"] + row["n_forget"] == size
        assert 0 <= row["macro_f1"] <= 1
    assert len(data["graphs"]) == plots
    for graph in data["graphs"]:
        png = client.get(graph["url"])
        assert png.status_code == 200 and png.content.startswith(b"\x89PNG")


def test_absent_or_corrupted_reports(monkeypatch, tmp_path):
    root = main.RESULTS / "03_final_evaluation"
    monkeypatch.setattr(main, "RESULTS", tmp_path)
    assert client.get("/api/results").status_code == 503
    clone = shutil.copytree(root, tmp_path / root.name)
    (clone / "results.csv").write_text("tampered")
    response = client.get("/api/results")
    assert response.status_code == 503 and str(tmp_path) not in response.text


def test_refuse_unknown_inputs():
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/results?partition=train").status_code == 422
    assert client.get("/api/graphs/test/report_manifest.json").status_code == 404
    choice = {"id": "P25", "target": "P25", "method": "salun", "seed": 0}
    assert client.post("/api/infer", json=choice).status_code == 404
    for invalid in ({"id": "../file"}, {"seed": 3}, {"target": "P00"}, {"image": "file.jpg"}):
        res = client.post("/api/infer", json=choice | invalid)
        assert res.status_code == 422 and res.json() == {"detail": "Invalid demo selection."}


def test_cpu_pair_and_corrupted_weight(monkeypatch):
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    from PIL import Image

    monkeypatch.setenv("LIVE_CPU", "1")
    root = inference.PRIVATE
    directory = root / "seed_0"
    directory.mkdir()
    (root / "samples").mkdir()
    Image.new("RGB", (250, 250)).save(root / "samples" / "P25.jpg")
    runs = []
    for method, classes, index in [("original", 62, 25), ("retrain_P25", 61, 25)]:
        model = models.resnet18(weights=None, num_classes=classes)
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.bias.zero_()
            model.fc.bias[index] = 20
        path = directory / f"{method}.pt"
        torch.save(model.state_dict(), path)
        runs.append(
            {
                "run_id": method + "_s0_a0001",
                "checkpoint": path.name,
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    data = json.dumps({"runs": runs}).encode()
    (directory / "run_manifest.json").write_bytes(data)
    monkeypatch.setattr(inference, "MANIFESTS", (hashlib.sha256(data).hexdigest(),))
    choice = {"id": "P25", "target": "P25", "method": "retrain", "seed": 0}
    assert client.get("/api/results").json()["samples"] == [choice]
    response = client.post("/api/infer", json=choice)
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["original"]["prediction"] == "P25"
    assert prediction["updated"]["prediction"] == "P26"
    assert prediction["updated"]["target_score"] is None
    (directory / runs[0]["checkpoint"]).write_bytes(b"broken")
    assert client.post("/api/infer", json=choice).status_code == 503
