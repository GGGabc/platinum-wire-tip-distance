"""Validation-selected choice of tip, using only predicted geometry and the segmented wire."""
import math
import numpy as np


def distance(a,b,p):
    dx,dy=b[0]-a[0], b[1]-a[1]
    return ((p[0]-a[0])*dy-(p[1]-a[1])*dx)/math.hypot(dx,dy)


def sample(values, xx, yy):
    """Bilinear sampling on the original 1920 × 1080 coordinate system."""
    h, w = values.shape
    x = np.clip(xx * w / 1920., 0., w-1.)
    y = np.clip(yy * h / 1080., 0., h-1.)
    lo_x = np.floor(x).astype(int)
    lo_y = np.floor(y).astype(int)
    hi_x, hi_y = np.minimum(lo_x+1, w-1), np.minimum(lo_y+1, h-1)
    tx, ty = x-lo_x, y-lo_y
    return (values[lo_y, lo_x] * (1-tx) * (1-ty) + values[hi_y, lo_x] * (1-tx) * ty
            + values[lo_y, hi_x] * tx * (1-ty) + values[hi_y, hi_x] * tx * ty)

def local_support(mask, tip):
    slopes = np.linspace(-.75, .75, 13)[:, None]
    x, y = tip

    def average(offsets):
        xx = x + np.asarray(offsets)
        yy = y + slopes*np.asarray(offsets)
        valid = (xx >= 0) & (xx < 1920) & (yy >= 0) & (yy < 1080)
        n = valid.sum(axis=1)
        scores = (sample(mask, xx, yy) * valid).sum(axis=1) / np.maximum(1, n)
        return n, scores

    nl, left = average([-8, -16, -24, -32, -40, -48])
    nr, right = average([12, 20, 28, 36, 48, 60])
    valid = (nl >= 3) & (nr >= 3)
    if not valid.any():
        return None
    i = np.where(valid, left, -1).argmax()
    return {"left": float(left[i]), "stop": float(left[i]-right[i]), "slope": float(slopes[i,0])}


def mouth_fraction(a, b, p):
    axis = np.subtract(b, a)
    return float(np.dot(np.subtract(p, a), axis) / np.dot(axis, axis))

def choose(a, b, baseline, candidate, mask, rule):
    old_distance = distance(a, b, baseline)
    new_distance = distance(a, b, candidate)
    shift = abs(new_distance - old_distance)
    fraction = mouth_fraction(a, b, candidate)
    band = rule["bands"]["inside" if new_distance < 0 else "exposed"]
    meta = {"distance_change": shift, "mouth_fraction": fraction, "band": band}
    if shift <= rule["minimum_distance_change"]:
        return baseline, False, "small_disagreement", meta
    if not band[0] <= fraction <= band[1]:
        return baseline, False, "outside_training_band", meta
    old_support = local_support(mask, baseline)
    support = local_support(mask, candidate)
    meta.update(old_support=old_support, new_support=support)
    if support is None or old_support is None:
        return baseline, False, "incomplete_context", meta
    if support["left"] < rule["minimum_wire_probability"]:
        return baseline, False, "weak_incoming_wire", meta
    if support["stop"] < rule["minimum_stop"] or support["stop"] - old_support["stop"] < rule["minimum_stop_gain"]:
        return baseline, False, "no_clearer_termination", meta
    return candidate, True, "supported_termination", meta
