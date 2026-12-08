"""Measure the signed distance from platinum wire tip to glass mouth on microscope images."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from methods.baseline.predict import predict_many


ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"}


def segmentation(paths, baselines):
    records = list(zip(map(str, paths), baselines, strict=True))
    executable = os.environ.get("PLATINUM_HEAT_PYTHON")
    if executable:
        worker = subprocess.run(
            [executable, "-m", "methods.segmentation.predict"], cwd=ROOT,
            input=json.dumps(records), capture_output=True, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        if worker.returncode:
            raise RuntimeError(worker.stderr.strip() or worker.stdout.strip())
        return json.loads(worker.stdout.strip().splitlines()[-1])
    from methods.segmentation.predict import predict
    return [predict(path, base) for path, base in records]


def distance(a, b, p):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx) / math.hypot(dx, dy)


def measure(paths, method="all"):
    baselines = predict_many(paths)
    proposals = segmentation(paths, baselines) if method != "baseline" else [None] * len(paths)
    if method in ("all", "confirm"):
        from methods.confirm import confirm_from_image
    rows = {}
    for path, base, proposal in zip(paths, baselines, proposals, strict=True):
        a, b = base["a"], base["b"]
        tips, decisions = {}, {}
        if method in ("all", "baseline"):
            tips["baseline"] = base["p"]
        if method in ("all", "range_guard"):
            tips["range_guard"] = proposal["p"]
            decisions["range_guard"] = {"changed": proposal["changed"], "reason": proposal["reason"]}
        if method in ("all", "confirm"):
            confirmed = confirm_from_image(path, base, proposal["joint_point"])
            tips["confirm"] = confirmed["p"]
            decisions["confirm"] = {k: confirmed[k] for k in ("changed", "support", "veto")}
        rows[path.name] = {"mouth": [a, b], "tips": tips,
                           "signed_distance_px": {m: distance(a, b, p) for m, p in tips.items()},
                           "decisions": decisions}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A single image or a directory of images")
    parser.add_argument("--method", choices=("all", "baseline", "range_guard", "confirm"), default="all")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this file")
    args = parser.parse_args()
    source = args.input.resolve(strict=True)
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS) if source.is_dir() else [source]
    if not paths:
        parser.error("No supported images found")
    report = json.dumps(measure(paths, args.method), indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
