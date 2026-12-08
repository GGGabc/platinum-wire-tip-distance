"""Confirm a proposed wire tip using two grayscale endpoint estimators."""

import hashlib
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from . import exterior, ridge, shaft

WEIGHTS = Path(__file__).resolve().parent / "weights"
HASHES = {
    "shaft.joblib": "25eb9617ccb2fc468ea6f59ac4f95162993802b5d2cee9a88e102d9038e320d6",
    "endpoint.npz": "c72f0d807ef4fc6d31c3a516cebc687d56b199db4b0ceace07199ad89e7000fd",
}
RADII = {"old_free": 13, "new_free": 14}


def _distance(a, b, p):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx) / math.hypot(dx, dy)


@lru_cache(maxsize=2)
def _model(name):
    path = WEIGHTS / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Frozen weight checksum mismatch for {name}")
    if name == "endpoint.npz":
        return ridge.Forest.load(path)
    return joblib.load(path)


def gray_observation(image_path, a, b, p, center, local_relative_views):
    """Find the frozen exterior grayscale track and its extent in original pixels."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with Image.open(image_path) as image:
        width, height = image.size
    empty = {
        "gray_exposed": False,
        "gray_border": False,
        "visible_endpoint": None,
        "visible_extent_px": None,
    }
    if b[1] <= a[1] + 30 or not all(
        0 <= x < width and 0 <= y < height for x, y in (a, b, p)
    ):
        return empty
    candidate, path = exterior.candidate(exterior.evidence(image_path, a, b), 3)
    if candidate["reach_px"] <= 0:
        return empty
    path = [q for q in path if _distance(a, b, q) >= 0]
    if not path:
        return empty
    fraction = (path[0][1] - a[1]) / (b[1] - a[1])
    if not (
        -0.03 <= fraction <= 1.03
        and candidate["occupancy"] >= 0.7
        and candidate["candidate_distance"] > 0
        and candidate["median_contrast"] >= 12
    ):
        return empty
    near = (
        _distance(a, b, p) > 0
        and center >= 0.45
        and local_relative_views >= 2
        and math.dist(p, [candidate["P_x"], candidate["P_y"]]) <= 45
    )
    exposed = (candidate["reach_px"] >= 112 and candidate["score"] >= 0.60 * 112) or (
        near and candidate["reach_px"] >= 12
    )
    border = bool(exposed and candidate["border"])
    return {
        "gray_exposed": bool(exposed),
        "gray_border": border,
        "visible_endpoint": path[-1] if border else None,
        "visible_extent_px": float(_distance(a, b, path[-1])) if border else None,
    }


def _left_proposal(image_path, a, b):
    field = ridge.make_field(image_path, a, b)
    features = field["features"]
    _, scores = _model("endpoint.npz").predict(features.reshape(-1, features.shape[-1]))
    iy, ix = np.unravel_index(scores.argmax(), features.shape[:2])
    point = [float(field["xx"][0, ix]), float(field["yy"][iy, 0])]
    _, values = ridge.path_record(field, iy, ix)
    # The frozen detector recorded each support sample to three decimals.
    trace = np.array([round(v, 3) for v in values])
    terminal = trace[-13:-1] if len(trace) >= 3 else trace
    supported = (
        len(trace) >= 6
        and np.mean(trace > 0.25) >= 0.45
        and np.median(terminal) >= 0.25
    )
    return point, bool(supported)


def predict(image_path, a, b, baseline_point, joint_point, *, gray_exposed):
    """Return selected tip and signed distance from original pixels and frozen proposals."""
    coordinates = np.asarray([a, b, baseline_point, joint_point], dtype=float)
    if coordinates.shape != (4, 2) or not np.isfinite(coordinates).all():
        raise ValueError("Expected four finite 2D points")
    a, b, base, joint = coordinates.tolist()
    with Image.open(image_path) as image:
        if image.size != (1920, 1080):
            raise ValueError(
                "This model expects original 1920 by 1080 microscope images"
            )
    if b[1] <= a[1]:
        raise ValueError("Expected predicted mouth endpoints ordered top to bottom")
    old_tip = None
    if not gray_exposed:
        rec = {"a": a, "b": b, "p": base, "state": "inside"}
        candidate = shaft.proposal(image_path, rec, _model("shaft.joblib"))
        if candidate is not None:
            old_tip = candidate["p"]
    left_tip, supported = _left_proposal(image_path, a, b)
    support, veto, evidence = [], [], {}
    for source, tip in (
        ("old_free", old_tip),
        ("new_free", left_tip if supported else None),
    ):
        if tip is None:
            continue
        baseline_gap, joint_gap = math.dist(tip, base), math.dist(tip, joint)
        evidence[source] = {"to_joint_px": joint_gap, "to_base_px": baseline_gap}
        if joint_gap <= RADII[source]:
            support.append(source)
        if baseline_gap <= RADII[source]:
            veto.append(source)
    shift = abs(_distance(a, b, joint) - _distance(a, b, base))
    changed = shift > 100 and bool(support) and not veto
    point = joint if changed else base
    return {
        "p": point,
        "distance_px": _distance(a, b, point),
        "changed": changed,
        "shift_px": shift,
        "support": support,
        "veto": veto,
        "evidence": evidence,
        "gray_exposed": bool(gray_exposed),
        "shaft_point": old_tip,
        "left_ridge_point": left_tip,
        "left_path_supported": supported,
    }


def confirm_from_image(image_path, baseline_dict, joint_point):
    """Measure from a raw image and image-only baseline/segmentation outputs."""
    a, b, p = (baseline_dict[key] for key in ("a", "b", "p"))
    gray = gray_observation(
        image_path,
        a,
        b,
        p,
        baseline_dict["center"],
        baseline_dict["local_relative_views"],
    )
    return {
        **predict(image_path, a, b, p, joint_point, gray_exposed=gray["gray_exposed"]),
        **gray,
    }
