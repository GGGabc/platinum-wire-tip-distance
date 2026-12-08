"""Endpoint regression on a dynamic-programming ridge from the left edge."""

import cv2
import numpy as np
from PIL import Image

STEP_X, STEP_Y = 8, 4


def shift_y(a, n):
    return a[np.clip(np.arange(a.shape[0]) + n, 0, a.shape[0] - 1)]


def track(evidence, entry=None):
    """A left-rooted maximum-score path with moves of at most 8 vertical pixels/column."""
    h, w = evidence.shape
    back = np.zeros((h, w), dtype=np.int8)
    scores = np.empty_like(evidence)
    short = np.empty_like(evidence)
    medium = np.empty_like(evidence)
    quality = np.empty_like(evidence)
    scores[:, 0] = evidence[:, 0]
    if entry is not None:
        scores[:, 0] -= np.minimum(300, np.abs(np.arange(h) - entry) * 1.5)
    short[:, 0] = medium[:, 0] = evidence[:, 0]
    quality[:, 0] = evidence[:, 0] > 0.25
    rows = np.arange(h)
    dirs = np.array([0, -1, 1, -2, 2])
    prev_rows = np.clip(rows[None, :] + dirs[:, None], 0, h - 1)
    penalty = np.array([0, 0.045, 0.045, 0.18, 0.18], np.float32)[:, None]
    for x in range(1, w):
        choices = (
            scores[prev_rows, x - 1]
            - penalty
            - 0.095 * np.abs(back[prev_rows, x - 1] - dirs[:, None])
        )
        best = np.argmax(choices, axis=0)
        prior = prev_rows[best, rows]
        back[:, x] = prior - rows
        scores[:, x] = choices[best, rows] + evidence[:, x]
        short[:, x] = short[prior, x - 1] * 0.76 + evidence[:, x] * 0.24
        medium[:, x] = medium[prior, x - 1] * 0.95 + evidence[:, x] * 0.05
        quality[:, x] = quality[prior, x - 1] * 0.93 + (evidence[:, x] > 0.25) * 0.07
    return scores, short, medium, quality, back


def make_field(image_path, a, b, entry_y=None):
    with Image.open(image_path) as im:
        width, height = im.size
        g = np.asarray(
            im.convert("L").resize((width // 2, height // 2), Image.Resampling.BOX),
            np.float32,
        )
    aperture = max(80, b[1] - a[1])
    top = max(0, int((a[1] - 0.46 * aperture) // 4) * 4)
    bottom = min(height, int((b[1] + 0.46 * aperture) // 4) * 4 + 4)
    g = g[top // 2 : bottom // 2, :]
    g = cv2.GaussianBlur(g, (3, 3), 0.6)
    sm = cv2.GaussianBlur(g, (0, 0), 8)
    std = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), 8) - sm * sm, 0))
    norm = 4 + 0.24 * std
    s = lambda v: np.ascontiguousarray(v[::2, ::4])
    chans = [s((g - sm) / norm), s(std) / 30, s(g) / 230]
    dark = []
    light = []
    for rad in (2, 4, 7, 11):
        upper, lower = shift_y(g, -rad), shift_y(g, rad)
        dark.append(s((np.minimum(upper, lower) - g) / norm))
        light.append(s((g - np.maximum(upper, lower)) / norm))
    chans.extend(dark + light)
    ridge = np.clip(np.maximum.reduce(dark[:3] + light[:3]), 0, 4)
    # Suppress broad illumination bands; both sides must contrast with the centre.
    narrow = np.maximum.reduce(dark[:2] + light[:2])
    ridge = np.minimum(ridge, np.maximum(0.1, narrow * 1.5 + 0.3))
    background = cv2.blur(ridge, (41, 11))
    evidence = np.clip(ridge - 0.5 * background, 0, 2.5)
    entry = (entry_y - top - 0.5) / STEP_Y if entry_y is not None else None
    score, left_s, left_m, left_q, back = track(evidence, entry)
    _rs, right_s, right_m, right_q, _ = track(evidence[:, ::-1].copy())
    right_s, right_m, right_q = right_s[:, ::-1], right_m[:, ::-1], right_q[:, ::-1]
    fun = lambda v: np.ascontiguousarray(v, dtype=np.float32)
    step = np.arange(1, evidence.shape[1] + 1)
    chans.extend(
        [
            evidence,
            background,
            score / step,
            (score - score.max(axis=0)) / np.sqrt(step),
            left_s,
            left_m,
            left_q,
            right_s,
            right_m,
            right_q,
            left_s - right_s,
            left_m - right_m,
            left_q - right_q,
        ]
    )
    for delta in (2, 5, 12):
        xx = np.arange(evidence.shape[1])
        before = np.maximum(0, xx - delta)
        after = np.minimum(xx + delta, len(xx) - 1)
        chans.extend(
            (
                left_s[:, before],
                right_s[:, after],
                left_s[:, before] - right_s[:, after],
            )
        )
    yy = top + 0.5 + np.arange(evidence.shape[0])[:, None] * STEP_Y
    xx = 0.5 + np.arange(evidence.shape[1])[None, :] * STEP_X
    mouth_x = a[0] + (yy - a[1]) * (b[0] - a[0]) / max(1, b[1] - a[1])
    chans.extend(
        (
            np.broadcast_to((yy - a[1]) / aperture, evidence.shape),
            np.clip((xx - mouth_x) / 100, -4, 4),
        )
    )
    return {
        "features": np.stack([fun(f) for f in chans], axis=2),
        "back": back,
        "top": top,
        "evidence": evidence,
        "size": (width, height),
        "xx": xx,
        "yy": yy,
    }


class Forest:
    """Small histogram random forest for continuous endpoint affinity."""

    def __init__(self, edges, feature, split, values):
        self.edges, self.feature, self.split, self.values = (
            edges,
            feature,
            split,
            values,
        )

    def quantize(self, x):
        return np.stack(
            [np.searchsorted(self.edges[i], x[:, i]) for i in range(x.shape[1])], 1
        ).astype(np.uint8)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(**{k: z[k] for k in z.files})

    def predict(self, x):
        xx = self.quantize(x)
        total = np.zeros(len(x), np.float32)
        rows = np.arange(len(x))
        for t in range(len(self.feature)):
            nodes = np.ones(len(x), np.int32)
            for depth in range(10):
                feat = self.feature[t, nodes]
                active = feat >= 0
                if not active.any():
                    break
                nodes[active] = 2 * nodes[active] + (
                    xx[rows[active], feat[active]] > self.split[t, nodes[active]]
                )
            total += self.values[t, nodes]
        return None, total / len(self.feature)


def path_record(field, iy, ix):
    pts = []
    ev = []
    for j in range(ix, -1, -1):
        pts.append([0.5 + j * STEP_X, field["top"] + 0.5 + iy * STEP_Y])
        ev.append(float(field["evidence"][iy, j]))
        iy += int(field["back"][iy, j])
    return list(reversed(pts)), list(reversed(ev))
