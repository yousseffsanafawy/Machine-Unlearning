"""Verify the running demo through the browser origin. Run with python demo/smoke.py."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


RESULTS = Path(__file__).resolve().parents[1] / "results"
REPORTS = {
    "test": ("03_final_evaluation", "results.csv", "across_seeds_summary.csv", 7),
    "validation": (
        "02_multi_seed_validation",
        "validation_by_target_seed.csv",
        "validation_across_seeds_summary.csv",
        4,
    ),
}
TRAINING = "e99e993b4a5fec759bf3af3d65cc3c7362fd6aca"
PRIVATE_MARKER = "private-smoke-sentinel.jpg"


def require(condition, message):
    if not condition:
        raise ValueError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def get_response(origin, path, status=200, media="application/json", body=None):
    request = Request(origin + path)
    if body is not None:
        request = Request(
            origin + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
    try:
        response = build_opener(NoRedirect).open(request, timeout=125 if body else 25)
    except HTTPError as error:
        response = error
    with response:
        require(response.status == status, f"{path}: expected {status}, received {response.status}")
        if media:
            require(
                response.headers.get_content_type() == media,
                f"{path}: unexpected content type",
            )
        content = response.read()
    if media == "application/json":
        return json.loads(content)
    return content


def csv_value(value):
    if not value:
        return None
    if value in ("True", "False"):
        return value == "True"
    if value.isdecimal():
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def compare_table(path, actual, keys, count):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        expected = [
            {field: csv_value(value) for field, value in row.items()}
            for row in csv.DictReader(stream)
        ]
    require(len(expected) == len(actual) == count, f"{path.name}: wrong row count")

    def index(rows):
        indexed = {tuple(row[key] for key in keys): row for row in rows}
        require(len(indexed) == count, f"{path.name}: duplicate comparison")
        return indexed

    reference = index(expected)
    received = index(actual)
    require(received.keys() == reference.keys(), f"{path.name}: unexpected selection")
    for key, row in reference.items():
        observed = received[key]
        require(observed.keys() == row.keys(), f"{path.name} {key}: unexpected fields")
        for field, value in row.items():
            actual_value = observed[field]
            require(
                type(actual_value) is type(value) and actual_value == value,
                f"{path.name} {key}: mismatch in {field}",
            )
    return reference


def check_report(origin, partition):
    folder, data, summary, plot_count = REPORTS[partition]
    root = RESULTS / folder
    payload = get_response(origin, "/api/results?partition=" + partition)
    require(
        set(payload) == {
            "partition", "campaign_id", "training_commit", "eval_commit",
            "rows", "summary", "graphs", "live", "samples",
        },
        f"{partition}: unexpected response fields",
    )
    require(payload["partition"] == partition, f"{partition}: wrong partition")
    require(payload["training_commit"] == TRAINING, "wrong training revision")
    if partition == "test":
        manifest = json.loads((root / "report_manifest.json").read_bytes())
        campaign, revision = manifest["eval_campaign_id"], manifest["eval_commit"]
    else:
        campaign, revision = "exp02_e99e993_20261227_01", None
    require(payload["campaign_id"] == campaign, f"{partition}: wrong campaign")
    require(payload["eval_commit"] == revision, f"{partition}: wrong evaluator")
    rows = compare_table(root / data, payload["rows"], ("seed", "target", "method"), 75)
    compare_table(root / summary, payload["summary"], ("method",), 5)
    require(len({r["run_id"] for r in rows.values()}) == 63, "wrong unique run count")
    plots = sorted((root / "graphs").glob("*.png"))
    expected = [{"name": p.name, "url": f"/api/graphs/{partition}/{p.name}"} for p in plots]
    require(len(plots) == plot_count and payload["graphs"] == expected, "wrong graph list")
    for plot, entry in zip(plots, expected):
        image = get_response(origin, entry["url"], media="image/png")
        require(image == plot.read_bytes(), f"{plot.name}: graph mismatch")
    samples = payload["samples"]
    require(payload["live"] is bool(samples), "inconsistent live availability")
    require(partition == "test" or not samples, "live samples exposed in validation")
    seen = set()
    for sample in samples:
        require(set(sample) == {"id", "seed", "target", "method"}, "unexpected sample fields")
        key = sample["seed"], sample["target"], sample["method"]
        require(
            key in rows and key not in seen and sample["id"] == sample["target"]
            and sample["method"] != "original" and type(sample["seed"]) is int,
            "invalid public sample choice",
        )
        seen.add(key)
    print(f"{partition}: 75 comparisons, 5 summaries, {plot_count} graphs verified")
    return payload, rows


def check_errors(origin, samples):
    choice = {"id": "P25", "target": "P25", "seed": 0, "method": "salun"}
    checks = (
        ("/api/results?partition=train", 422, None),
        ("/api/graphs/test/missing.png", 404, None),
        ("/api/graphs/validation/missing.png", 404, None),
        ("/api/graphs/test/report_manifest.json", 404, None),
        ("/api/infer", 404, {**choice, "id": "P00"}),
        ("/api/infer", 422, {**choice, "id": "../" + PRIVATE_MARKER}),
        ("/api/infer", 422, {**choice, "image": PRIVATE_MARKER}),
    )
    if choice not in samples:
        checks += (("/api/infer", 404, choice),)
    for path, status, body in checks:
        error = get_response(origin, path, status, body=body)
        require(set(error) == {"detail"}, f"{path}: unexpected error fields")
        detail = error["detail"]
        require(
            isinstance(detail, str) and detail and PRIVATE_MARKER not in detail
            and "/" not in detail and "\\" not in detail,
            f"{path}: unsafe error detail",
        )
    require(not get_response(origin, "/api/private", 404, media=None), "private route exposed")
    print("Missing assets, invalid requests and private-route rejection verified")


def check_live(origin, samples, rows):
    require(samples, "no live sample available")
    choice = next((s for s in samples if s["method"] == "retrain"), samples[0])
    result = get_response(origin, "/api/infer", body=choice)
    require(set(result) == {"original", "updated", "elapsed_seconds"}, "unexpected live fields")
    elapsed = result["elapsed_seconds"]
    require(math.isfinite(elapsed) and elapsed >= 0, "invalid live timing")
    for name, method in (("original", "original"), ("updated", choice["method"])):
        item = result[name]
        row = rows[choice["seed"], choice["target"], method]
        require(
            set(item) == {"prediction", "confidence", "target_score", "threshold", "run_id"},
            "unexpected prediction fields",
        )
        require(item["run_id"] == row["run_id"], "wrong checkpoint")
        require(item["threshold"] == row["threshold"], "wrong threshold")
        confidence, prediction = item["confidence"], item["prediction"]
        require(0 <= confidence <= 1, "invalid confidence")
        require((prediction == "Unknown") == (confidence < row["threshold"]), "bad rejection")
        require(
            prediction == "Unknown" or prediction in {f"P{i:02d}" for i in range(62)},
            "unexpected prediction label",
        )
        if method == "retrain":
            require(
                item["target_score"] is None and prediction != choice["target"],
                "deleted class",
            )
        else:
            require(0 <= item["target_score"] <= confidence, "invalid target score")
    print(f"Live inference verified for {choice['target']} with {choice['method']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:3000")
    parser.add_argument("--live", action="store_true", help="require and run one approved CPU pair")
    args = parser.parse_args()
    origin = args.base_url.rstrip("/")
    url = urlsplit(origin)
    require(
        url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        and not (url.path or url.query or url.fragment or url.username or url.password),
        "expected a loopback HTTP origin",
    )
    html = get_response(origin, "/", media="text/html")
    require(b"Forget Me" in html, "missing demo page")
    require(get_response(origin, "/api/health") == {"status": "ok"}, "unhealthy service")
    test, rows = check_report(origin, "test")
    require(get_response(origin, "/api/results") == test, "default results differ from test")
    check_report(origin, "validation")
    check_errors(origin, test["samples"])
    if args.live:
        check_live(origin, test["samples"], rows)
    else:
        print(f"Live pairs listed: {len(test['samples'])}. Use --live to exercise inference.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
    print("PASS")
