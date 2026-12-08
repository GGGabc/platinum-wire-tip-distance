"""Compare a fresh three-method test run to the frozen mouth and tip coordinates."""
import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="JSON produced by predict.py on data/images/test")
    args = parser.parse_args()
    frozen_path = Path(__file__).resolve().parents[1] / "results/predictions.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    replay = json.loads(args.run.read_text(encoding="utf-8"))
    if set(replay) != {key + ".jpg" for key in frozen}:
        raise ValueError("Expected one inference result for each of the 76 test files")
    max_error = {"mouth": 0., "baseline": 0., "range_guard": 0., "confirm": 0.}
    for key, reference in frozen.items():
        row = replay[key + ".jpg"]
        if len(row["mouth"]) != 2 or row["tips"].keys() != reference["tips"].keys():
            raise ValueError(f"Incomplete coordinates for {key}")
        pairs = [("mouth", actual, expected) for actual, expected in zip(row["mouth"], reference["mouth"])]
        pairs.extend((m, row["tips"][m], xy) for m, xy in reference["tips"].items())
        for m, actual, expected in pairs:
            deviation = math.dist(actual, expected)
            if not math.isfinite(deviation) or deviation > .01:
                raise ValueError(f"{key} {m}: coordinate differs by {deviation} px")
            max_error[m] = max(max_error[m], deviation)
    print(f"{len(frozen)} images. Maximum coordinate deviation in original pixels: {max_error}")


if __name__ == "__main__":
    main()
