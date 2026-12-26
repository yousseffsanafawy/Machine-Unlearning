"""Check the frozen training protocol using public validation records only."""

import csv
import json

from forget_me.utils.config import PATHS, load_yaml


def test_gate2_selections_match_validation_and_protocol():
    pilot = PATHS.root / "results/01_p25_seed0_validation/validation.csv"
    with pilot.open(encoding="utf-8", newline="") as file:
        selected = [r for r in csv.DictReader(file) if r["selected"] == "True"]
    assert len(selected) == 3
    assert {r["method"] for r in selected} == {"fine_tuning", "rl", "salun"}
    for row in selected:
        assert (row["target_public_id"], row["seed"], row["passed_guard"]) == ("P25", "0", "True")
        method = row["method"]
        cfg = load_yaml(PATHS.configs / "unlearning" / f"{method}.yaml")
        assert cfg["method"] == method
        assert cfg["lr"] == float(row["lr"]) == 0.01
        assert cfg["epochs"] == int(row["epoch"]) == (5 if method == "fine_tuning" else 3)
        assert (cfg["optimizer"], cfg["momentum"], cfg["weight_decay"]) == ("sgd", 0.9, 0.0)
        assert (cfg["batch_size"], cfg["num_workers"]) == (32, 0)
        assert cfg["random_labels"] == (None if method == "fine_tuning" else "random_labels.json")
        assert cfg["mask_density"] == (0.5 if method == "salun" else None)


def test_gate2_keeps_baseline_and_split_protocol():
    model = load_yaml(PATHS.configs / "model/resnet18.yaml")
    data = load_yaml(PATHS.configs / "data/lfw.yaml")
    targets = json.loads((PATHS.splits / "targets.json").read_bytes())
    assert data["subset"] == {"min_images_per_identity": 20, "identities_expected": 62}
    assert model["head"] == {"original": 62, "retrained": 61}
    assert model["optimizer"] == {"name": "adamw", "lr": 1e-4, "weight_decay": 1e-4}
    assert model["schedule"] == {"epochs": 15, "scheduler": "cosine"}
    assert model["loader"]["batch_size"] == 32
    assert model["deterministic"]["training_seeds"] == [0, 1, 2]
    assert model["deterministic"]["split_seed"] == targets["split_seed"] == 42
    assert targets["target_public_ids"] == ["P25", "P21", "P24", "P05", "P58"]
