"""Compute the segmentation tip and apply the validation-selected decision."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from .decision import choose, distance
from .network import Extractor, JointHead, decode
from .readout import SIZE, all_views, endpoint_map


HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def load_model():
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    weights = torch.load(HERE / "centerline_tip.pt", map_location="cpu", weights_only=True)
    head = JointHead().to(memory_format=torch.channels_last)
    head.load_state_dict(weights["head"])
    rule = json.loads((HERE / "rule.json").read_text(encoding="utf-8"))
    return Extractor(weights["encoder"]), head.eval(), weights["readout"], rule


def predict(image_path, baseline):
    extractor, head, (views, threshold, decay), rule = load_model()
    mask, endpoint = all_views(extractor, head, Path(image_path), views)[views]
    joint = decode(endpoint_map(mask, endpoint, threshold, decay), SIZE)["p"]
    # The validated decision used an 8-bit segmentation probability map.
    probabilities = np.rint(mask.clip(0, 1) * 255).astype(np.float32) / 255.
    a, b, p = (baseline[k] for k in ("a", "b", "p"))
    chosen, changed, reason, _ = choose(a, b, p, joint, probabilities, rule)
    return dict(p=chosen, joint_point=joint, signed_distance_px=distance(a, b, chosen),
                changed=changed, reason=reason)


if __name__ == "__main__":
    records = json.load(sys.stdin)
    print(json.dumps([predict(path, base) for path, base in records], allow_nan=False))
