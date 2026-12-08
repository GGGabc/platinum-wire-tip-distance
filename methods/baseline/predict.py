"""Public entry point for the heatmap plus centerline-ranking baseline."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from .features import CandidateTrace


@lru_cache(maxsize=1)
def ranker():
    with np.load(Path(__file__).parent / "weights/boosted_ranker.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive}


def center_probabilities(x):
    """Evaluate the frozen 115 numerical gradient-boosted trees on finite inputs."""
    trees = ranker()
    rows = np.arange(len(x))
    logit = np.full(len(x), trees["bias"][0])
    for start in trees["offset"]:
        idx = np.full(len(x), start)
        branch = ~trees["leaf"][idx].astype(bool)
        while branch.any():
            at = idx[branch]
            left = x[rows[branch], trees["feature"][at]] <= trees["threshold"][at]
            idx[branch] = start + np.where(left, trees["left"][at], trees["right"][at])
            branch = ~trees["leaf"][idx].astype(bool)
        logit += trees["value"][idx]
    return expit(logit)


def choose(image_path, heat):
    peaks = np.asarray(heat["candidates"])
    coords = np.vstack((heat["consensus"], peaks[:, :2]))
    features, rays = CandidateTrace(image_path).describe(coords)
    centers = center_probabilities(features)
    delta = coords[:, None] - coords[None, 1:]
    influence = np.exp(-np.sum(delta**2, axis=2) / (2*18**2))
    support = (influence * peaks[:, 2]).reshape(len(coords), 6, 5).max(2).mean(1)
    support /= max(.10, support.max())
    a, b = np.asarray(heat["a"]), np.asarray(heat["b"])
    dx, dy = b-a
    outside = coords[:, 0] > (a[0]+b[0])/2
    slope = np.where(outside, rays["slope"].astype(float), -dx/max(5., dy))
    fraction = (coords[:, 1]+rays["offset"]-a[1]+slope*(a[0]-coords[:, 0])) / np.maximum(5., dy-slope*dx)
    excess = np.maximum.reduce([np.zeros(len(coords)), -fraction, fraction-1])
    aperture = np.clip((excess-.08)/.22, 0, 1)
    ranks = centers + .30*support - .35*aperture
    k = int(ranks.argmax())
    if np.linalg.norm(coords[k] - coords[0]) <= 12 or ranks[k]-ranks[0] < .04:
        k = 0
    local = (np.linalg.norm(coords[k]-peaks[:, :2], axis=1) <= 38).reshape(6, 5)
    scores = peaks[:, 2].reshape(6, 5)
    best_local = np.where(local, scores, 0.).max(axis=1)
    votes = (best_local > 0) & (best_local >= .5*scores.max(axis=1))
    return dict(a=a.tolist(), b=b.tolist(), p=coords[k].tolist(),
                center=float(centers[k]), local_relative_views=int(votes.sum()),
                selected_index=k, tip_score=heat["tip_score"], votes=heat["votes"])


def predict_many(image_paths):
    """Rank the landmarks from original images, in input order, with one model load."""
    paths = [Path(p).resolve(strict=True) for p in image_paths]
    heat_python = os.environ.get("PLATINUM_HEAT_PYTHON")
    if heat_python:
        worker = subprocess.run(
            [heat_python, "-m", "methods.baseline.heatmap"], cwd=Path(__file__).resolve().parents[2],
            input=json.dumps([str(p) for p in paths]), capture_output=True, text=True, encoding="utf8",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        if worker.returncode:
            raise RuntimeError(f"Heatmap worker failed: {worker.stderr.strip()}")
        # Some native CPU builds write a diagnostic to stdout when imported.
        # The worker emits the entire result as one final JSON line.
        rows = json.loads(worker.stdout.rstrip().rsplit("\n", 1)[-1])
    else:
        from .heatmap import run
        rows = map(run, paths)
    return [choose(p, row) for p, row in zip(paths, rows, strict=True)]


def predict(image_path):
    """Return a, b and p as original-image [x, y], plus image-derived ranking evidence."""
    return predict_many([image_path])[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    print(json.dumps(predict(parser.parse_args().image), indent=2, allow_nan=False))
