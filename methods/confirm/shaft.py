"""Interior endpoint regression from bilateral grayscale contrasts and path features."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from threadpoolctl import threadpool_limits

FACTOR = 4


def paths(field, alpha, reverse=False):
    # A directed path travels through successive x columns with at most one
    # grid cell vertical displacement. One slope change step has a small cost.
    xfield = field[:, ::-1] if reverse else field
    out = np.empty_like(xfield)
    current = xfield[:, 0].copy()
    for j in range(xfield.shape[1]):
        prev = current.copy()
        prev[1:] = np.maximum(prev[1:], current[:-1] - 0.08)
        prev[:-1] = np.maximum(prev[:-1], current[1:] - 0.08)
        current = alpha * prev + (1.0 - alpha) * xfield[:, j]
        out[:, j] = current
    return out[:, ::-1] if reverse else out


def shifted(arr, dx, dy=0):
    h, w = arr.shape
    x = np.clip(np.arange(w) + dx, 0, w - 1)
    y = np.clip(np.arange(h) + dy, 0, h - 1)
    return arr[y[:, None], x]


def fields(image, r):
    a, b = np.asarray(r["a"]), np.asarray(r["b"])
    with Image.open(image) as im:
        w, h = im.size
        g = np.asarray(
            im.convert("L").resize((w // FACTOR, h // FACTOR), Image.Resampling.BOX),
            np.float32,
        )
    origin = (FACTOR - 1) / 2
    height = max(48, b[1] - a[1])
    y0 = int(np.clip((a[1] - 0.25 * height - origin) // FACTOR, 0, g.shape[0] - 3))
    y1 = int(np.clip((b[1] + 0.25 * height - origin) // FACTOR + 1, y0 + 2, g.shape[0]))
    x1 = int(np.clip((max(a[0], b[0]) + 24) // FACTOR + 1, 2, g.shape[1]))
    g = gaussian_filter(g[y0:y1, :x1], 0.5)
    ys, xs = np.indices(g.shape, dtype="float32")
    ys = (ys + y0) * FACTOR + origin
    xs = xs * FACTOR + origin
    dy = b[1] - a[1]
    xmouth = (
        (a[0] + (b[0] - a[0]) * (ys - a[1]) / dy) if abs(dy) > 1 else max(a[0], b[0])
    )
    valid = (
        (ys >= a[1] - 0.10 * height) & (ys <= b[1] + 0.10 * height) & (xs <= xmouth + 4)
    )
    bg = gaussian_filter(g, 8.0)
    local_sigma = np.sqrt(
        np.maximum(0, gaussian_filter(g * g, 6) - gaussian_filter(g, 6) ** 2)
    )
    norm = 7 + 0.4 * local_sigma
    channels = [(g - bg) / norm, np.clip(local_sigma / 30, 0, 6), (ys - a[1]) / height]
    dark = []
    bright = []
    for radius in (1, 2, 4, 6):
        top, bottom = shifted(g, 0, -radius), shifted(g, 0, radius)
        dark.append(np.maximum(0, np.minimum(top, bottom) - g) / norm)
        bright.append(np.maximum(0, g - np.maximum(top, bottom)) / norm)
    channels.extend(dark + bright)
    dr = np.maximum.reduce(dark)
    br = np.maximum.reduce(bright)
    wire = np.maximum(dr, br)
    # Narrow ridge in otherwise unstable/high-contrast backgrounds.
    response = np.clip(wire, 0, 5)
    wide = maximum_filter(response, size=(3, 1))
    long_sources = (wide, np.minimum(dr, 5), np.minimum(br, 5))
    for j, src in enumerate(long_sources):
        decays = (0.87, 0.96, 0.985) if j == 0 else (0.94,)
        for decay in decays:
            left = paths(src, decay)
            right = paths(src, decay, reverse=True)
            before = shifted(left, -2)
            after = shifted(right, 2)
            channels.extend((before, after, before - after))
    for length in (2, 5, 12, 24):
        for src in (wide, dr, br):
            axis_mean = uniform_filter(src, size=(1, length), mode="nearest")
            before = shifted(axis_mean, -length // 2 - 1)
            after = shifted(axis_mean, length // 2 + 1)
            channels.extend((before, after, before - after))
    return np.stack(channels, axis=-1).astype("float32"), valid, xs, ys


def proposal(image, r, model):
    base = np.asarray(r["p"])
    if r["state"] == "exposed":
        return None
    feat, valid, x, y = fields(image, r)
    if not valid.any():
        return None
    with threadpool_limits(limits=2):
        values = model.predict(feat[valid])
    scores = np.full(valid.shape, -1.0)
    scores[valid] = values
    local = valid & (np.hypot(x - base[0], y - base[1]) <= 18)
    near = float(np.max(scores[local])) if local.any() else -1.0
    by, bx = np.unravel_index(np.argmax(scores), scores.shape)
    peak = np.array([x[by, bx], y[by, bx]], float)
    # Average the tiny neighbourhood of the maximum for grid-independent xy.
    neighbourhood = valid & (np.hypot(x - peak[0], y - peak[1]) < 8)
    weights = np.exp(12 * (scores[neighbourhood] - scores[by, bx]))
    p = [float(np.average(z[neighbourhood], weights=weights)) for z in (x, y)]
    return {
        "p": p,
        "strength": float(scores[by, bx]),
        "gain": float(scores[by, bx] - near),
        "shift": float(np.linalg.norm(np.subtract(p, base))),
    }
