"""Rectify the mouth and trace narrow exterior contrast along grayscale ridges."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

STEP = 4
LEFT = 5


def rectify(gray, a, b):
    h, w = gray.shape
    ay, by = a[1], b[1]
    lo = max(2, int(min(ay, by) / STEP) - 28)
    hi = min(h - 2, int(max(ay, by) / STEP) + 29)
    ys = np.arange(lo, hi)
    xline = (a[0] + (STEP * ys - ay) * (b[0] - a[0]) / max(by - ay, 2)) / STEP
    steps = max(4, int(w - np.min(xline) + LEFT))
    xgrid = xline[:, None] + np.arange(steps)[None, :] - LEFT
    ygrid = np.broadcast_to(ys[:, None], xgrid.shape)
    field = map_coordinates(gray, [ygrid, xgrid], order=1, mode="nearest")
    return field, xgrid, ys


def evidence(image_path, a, b):
    with Image.open(image_path) as im:
        width, height = im.size
        pix = np.asarray(
            im.convert("L").resize(
                (width // 4, height // 4), Image.Resampling.BILINEAR
            ),
            dtype="f",
        )
    crop, xgrid, ys = rectify(pix, a, b)
    field = gaussian_filter(crop, (0.42, 0.45))
    yy = np.arange(len(ys))
    dark = np.zeros_like(field)
    for radius in (2, 4, 7):
        up = field[np.clip(yy - radius, 0, len(yy) - 1)]
        down = field[np.clip(yy + radius, 0, len(yy) - 1)]
        dark = np.maximum(dark, np.minimum(up, down) - field)
    # A reflective wire can have a bright core bounded by TWO dark edges.
    pair = np.zeros_like(field)
    offset = np.zeros_like(field, dtype=np.int8)
    for radius in (1, 2, 3):
        up = np.clip(yy - radius, 0, len(yy) - 1)
        down = np.clip(yy + radius, 0, len(yy) - 1)
        strength = np.minimum(dark[up], dark[down])
        core = np.minimum(field - field[up], field - field[down])
        strength = np.minimum(strength, core)
        better = strength > pair
        pair = np.maximum(pair, strength)
        offset[better] = radius
    response = np.maximum(dark, pair)
    body = (ys * 4 > a[1] + 0.12 * (b[1] - a[1])) & (
        ys * 4 < b[1] - 0.12 * (b[1] - a[1])
    )
    # From the predicted direction of the mouth only; find where the textured
    # glass ends across most rows, suppressing isolated rim particles.
    activity = np.quantile(
        np.abs(field - gaussian_filter1d(field, 2.8, axis=0))[body], 0.75, axis=0
    )
    smooth = np.convolve(activity, np.ones(3) / 3, mode="same")
    mouth = LEFT
    choices = np.flatnonzero(smooth[mouth : mouth + 16] < 2.0)
    rim = mouth + int(choices[0]) if len(choices) else mouth
    start = rim + 2
    mask = (ys * 4 >= a[1] + 3) & (ys * 4 <= b[1] - 3)
    # Seed the strongest exterior tracks in several windows, at most 6 modes
    # per window, then seek their continuation in both directions.
    seeds = set()
    for lo, hi in ((0, 4), (2, 12), (5, 21), (8, 34)):
        seg = response[:, start + lo : start + hi]
        if not seg.size:
            continue
        ranks = np.argsort(-np.where(mask, seg.mean(axis=1), -1e8))
        new = []
        for pos in ranks:
            if not mask[pos] or len(new) == 6:
                break
            if all(abs(int(pos) - old) >= 3 for old in new):
                new.append(int(pos))
                seeds.add(int(pos))
    seeds = np.array(sorted(seeds) or [len(ys) // 2])
    support = gaussian_filter1d(response, 0.85, axis=1)
    ncol = response.shape[1]
    tr = np.zeros((len(seeds), ncol), np.int16)
    for xs, direction in ((range(start, ncol), 1), (range(start - 1, -1, -1), -1)):
        curr = seeds.copy()
        velocity = np.zeros(len(curr))
        for j in xs:
            off = np.arange(-1, 2)[:, None]
            h = np.clip(curr + off, 1, len(ys) - 2)
            quality = (
                0.65 * support[h, j]
                + 0.35 * support[h, np.clip(j + 2 * direction, 0, ncol - 1)]
            )
            step = (
                np.argmax(
                    quality - np.abs(off) * 1.3 - np.abs(off - velocity) * 1.5, axis=0
                )
                - 1
            )
            curr = curr + step
            curr = np.clip(curr, 1, len(ys) - 2)
            velocity = 0.65 * velocity + 0.35 * step
            tr[:, j] = curr
    col = np.arange(ncol)
    return {
        "a": a,
        "b": b,
        "width": width,
        "tr": tr,
        "response": response[tr, col],
        "pair": pair[tr, col],
        "x": 4 * xgrid[tr, col],
        "y": 4 * ys[tr],
        "start": start,
        "rim": rim,
        "step": 4,
    }


def candidate(e, t):
    n, _m = e["tr"].shape
    start = e["start"]
    best = None
    for i in range(n):
        valid = np.flatnonzero((e["x"][i] >= 0) & (e["x"][i] <= e["width"] - 3))
        if not len(valid) or valid[-1] < start + 1:
            continue
        limit = valid[-1] + 1
        s = e["response"][i]
        on = s >= t
        # Allow gaps of up to 12 px from reflections. Stop on a four-column gap.
        gaps = np.flatnonzero(
            np.convolve(
                (~on[start:limit]).astype(np.int16), np.ones(4, np.int16), "valid"
            )
            == 4
        )
        stop = start + int(gaps[0]) if len(gaps) else limit
        ids = np.flatnonzero(on[start:stop])
        if not len(ids):
            continue
        end = start + int(ids[-1])
        seg = s[start : end + 1]
        reach = 4 * (end - e["rim"])
        continuity = float(on[max(0, e["rim"] - 5) : start + 1].mean())
        # Need a connection at the mouth or a very strong outside extension.
        inner_factor = 0.65 + 0.35 * min(1, continuity / 0.5)
        strength = float(np.median(seg))
        occupancy = float(np.mean(seg >= t))
        score = reach * occupancy * min(1.0, strength / max(12, t)) * inner_factor
        xy = (float(e["x"][i, end]), float(e["y"][i, end]))
        border = int(e["width"] - 1 - xy[0] <= 12)
        edge = e["b"] - e["a"]
        distance = float(
            np.dot(np.array(xy) - e["a"], [edge[1], -edge[0]]) / np.linalg.norm(edge)
        )
        result = {
            "score": float(score),
            "P_x": xy[0],
            "P_y": xy[1],
            "candidate_distance": distance,
            "path_index": i,
            "end": end,
            "reach_px": int(reach),
            "median_contrast": strength,
            "occupancy": occupancy,
            "inside_support": continuity,
            "border": border,
            "pair_fraction": float(np.mean(e["pair"][i, start : end + 1] >= t)),
        }
        if best is None or result["score"] > best["score"]:
            best = result
    if best is None:
        best = {
            "score": 0.0,
            "P_x": "",
            "P_y": "",
            "candidate_distance": "",
            "path_index": 0,
            "end": start,
            "reach_px": 0,
            "median_contrast": 0.0,
            "occupancy": 0.0,
            "inside_support": 0.0,
            "border": 0,
            "pair_fraction": 0.0,
        }
    i = best["path_index"]
    end = best["end"]
    cols = np.unique(np.r_[np.arange(0, end + 1, 2), end])
    path = [[round(float(e["x"][i, j]), 1), int(e["y"][i, j])] for j in cols]
    return best, path
