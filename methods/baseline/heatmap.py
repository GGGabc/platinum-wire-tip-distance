"""Generate heatmap consensus, mouth landmarks and 30 candidates from image pixels."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from .network import H, OH, OW, W, VIEWS, LandmarkNet, decode, features, peak, transform


@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    weights = Path(__file__).parent / "weights/heatmap.pt"
    network = LandmarkNet()
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    return network.eval()


@torch.inference_mode()
def run(image_path):
    gray = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or min(gray.shape) < 64:
        raise ValueError(f"Expected a microscope image at least 64 px on each side: {image_path}")
    height, width = gray.shape
    size = np.array([width, height])
    resized = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
    views = [transform(resized, *params) for params in VIEWS]
    batch = torch.from_numpy(np.stack([features(view) for view, _ in views]))
    maps = model()(batch).sigmoid().cpu().numpy()
    points, _ = decode(maps[0], size)
    tips, scores, candidates = [], [], []
    for (_, affine), channels in zip(views, maps):
        corners = np.array([[0, 0], [W-1, H-1]]) @ affine[:, :2].T + affine[:, 2]
        lo = np.maximum(0, np.ceil(corners.min(axis=0)/2)).astype(int)
        hi = np.minimum([OW, OH], np.floor(corners.max(axis=0)/2)+1).astype(int)
        prob = channels[2, lo[1]:hi[1], lo[0]:hi[0]].copy()
        inverse = cv2.invertAffineTransform(affine)
        for order in range(5):
            pos, score = peak(prob)
            unwarped = (inverse[:, :2] @ (2*(pos+lo)) + inverse[:, 2]) * size / [W, H]
            if order == 0:
                tips.append(unwarped)
                scores.append(score)
            candidates.append([*np.clip(unwarped, [0, 0], size-1), score])
            y, x = np.unravel_index(prob.argmax(), prob.shape)
            cv2.circle(prob, (int(x), int(y)), 7, 0., -1)
    tips = np.asarray(tips)
    tolerance = .007 * np.linalg.norm(size)
    distances = np.linalg.norm(tips[:, None] - tips[None, :], axis=2)
    agreement = np.exp(-.5 * (distances / tolerance)**2)
    support = 1 / (1 + np.exp(-(np.asarray(scores)-.15)/.10))
    repeatability = (agreement * support).mean(axis=1)
    winner = repeatability.argmax()
    nearby = distances[winner] <= tolerance
    return dict(a=points[0].tolist(), b=points[1].tolist(),
                consensus=np.median(tips[nearby], axis=0).tolist(), tip_score=float(repeatability[winner]),
                votes=int(nearby.sum()), size=size.tolist(), candidates=np.asarray(candidates).tolist())


if __name__ == "__main__":
    # Used by the optional split-environment entry point. Standard input is a
    # JSON list, so image names are independent of shell/command-line quoting.
    print(json.dumps([run(path) for path in json.load(sys.stdin)], allow_nan=False))
