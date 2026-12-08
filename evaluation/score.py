"""Verify the dataset and reproduce the published 76-image comparison with Python's standard library."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
METHODS = ("baseline", "range_guard", "confirm")
METHOD_NAMES = {
    "baseline": "多视图热图＋中心线候选排序",
    "range_guard": "基准＋中心线分割辅助选点（验证集选中）",
    "confirm": "基准＋独立灰度轨迹确认分割端点",
}
REVIEW_STATES = {"readable", "terminal_outside", "terminal_unresolved"}
SIZE = (1920, 1080)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest():
    with (DATA / "split.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {"split.csv", "data.yaml"}
    require(Counter(r["split"] for r in rows) == {"train": 231, "val": 44, "test": 76}, "Split counts")
    require(len({r["sha256"] for r in rows}) == len({r["image"] for r in rows}) == len(rows), "Duplicate image")
    groups = {s: {r["group"] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
    require(sum(map(len, groups.values())) == len(set.union(*groups.values())), "Overlapping split groups")
    listed = {}
    for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, relative = line.split("  ", 1)
        require(relative not in listed, "Duplicate checksum line: " + relative)
        listed[relative] = digest
    edits = json.loads((DATA / "metadata_edits.json").read_text(encoding="utf-8"))["edited_files"]
    require(set(edits) == {f"images/train/P{i}.jpg" for i in range(10, 15)}, "Metadata edit inventory")
    for row in rows:
        name = row["image"]
        require(Path(name).name == name and Path(name).suffix == ".jpg", "Unexpected image name")
        split = row["split"]
        image = f"images/{split}/{name}"
        expected.update((image, f"labels/{split}/{Path(name).stem}.txt"))
        if image in edits:
            require(row["sha256"] == edits[image]["original_sha256"]
                    and listed.get(image) == edits[image]["public_sha256"], "Metadata edit hash mismatch: " + name)
        else:
            require(listed.get(image) == row["sha256"], "Manifest disagrees with inventory: " + name)
    require(expected == set(listed), "Asset inventory differs from the split manifest")
    for rel, digest in listed.items():
        require(sha256(DATA / rel) == digest, "SHA-256 mismatch for data/" + rel)
    return rows


def signed_distance(a, b, p):
    dx, dy = b[0] - a[0], b[1] - a[1]
    require(b[1] > a[1], "Mouth endpoints must be ordered top to bottom")
    return ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx) / math.hypot(dx, dy)


def load_reference(row):
    stem = Path(row["image"]).stem
    label = DATA / "labels" / row["split"] / (stem + ".txt")
    fields = [float(v) for v in label.read_text(encoding="utf-8-sig").split()]
    require(len(fields) == 14, f"Expected one box and three keypoints in {stem}")
    vis = fields[7::3]
    require(all(v in (0, 1, 2) for v in vis), "Unexpected keypoint visibility")
    a, b, p = ([fields[i] * SIZE[0], fields[i + 1] * SIZE[1]] for i in (5, 8, 11))
    return (a, b, p) if vis == [2, 2, 2] else None


def check_point(p):
    require(isinstance(p, list) and len(p) == 2 and all(math.isfinite(v) for v in p), "Invalid (x,y)")
    return p


def compare(rows, predictions):
    test_rows = [r for r in rows if r["split"] == "test"]
    require(set(predictions) == {Path(r["image"]).stem for r in test_rows}, "Test images differ")
    records = []
    for row in test_rows:
        name = Path(row["image"]).stem
        pred = predictions[name]
        require(pred["image_sha256"] == row["sha256"], "Prediction image hash mismatch: " + name)
        require(set(pred["tips"]) == set(METHODS), "Wrong method set: " + name)
        a, b = map(check_point, pred["mouth"])
        ref = load_reference(row)
        ref_d = signed_distance(*ref) if ref is not None else None
        state = "unknown" if ref is None else ("inside" if ref_d < 0 else "exposed")
        review = pred["visual_review"]
        require(review in REVIEW_STATES, "Unknown visibility review: " + name)
        visible_end = pred["visible_end_xy"]
        require((review == "terminal_outside") == (visible_end is not None), "Missing or unexpected extent")
        extent = signed_distance(a, b, check_point(visible_end)) if visible_end is not None else None
        result = dict(image=name, group=row["group"], reference_state=state, reference_distance_px=ref_d,
                      visual_review=review, visible_extent_px=extent)
        scored = review == "readable" and ref is not None
        for method in METHODS:
            p = check_point(pred["tips"][method])
            distance = signed_distance(a, b, p)
            result[f"{method}_distance_px"] = distance
            result[f"{method}_reported_distance_px"] = distance if review == "readable" else None
            result[f"{method}_absolute_error_px"] = abs(distance - ref_d) if scored else None
            result[f"{method}_tip_error_px"] = math.dist(p, ref[2]) if scored else None
        records.append(result)
    return records


def metrics(values):
    ordered = sorted(values)
    i = 0.9 * (len(ordered) - 1)
    lo = math.floor(i)
    p90 = ordered[lo] + (ordered[math.ceil(i)] - ordered[lo]) * (i - lo)
    return dict(max_abs_px=max(values), mean_abs_px=statistics.mean(values), p90_px=p90,
                within_10_px=sum(x <= 10 for x in values), over_100_px=sum(x > 100 for x in values))


def summary(records):
    scopes = {"all": records, "readable": [r for r in records if r["visual_review"] == "readable"],
              "inside": [r for r in records if r["reference_state"] == "inside"],
              "exposed": [r for r in records if r["reference_state"] == "exposed"]}
    result = {}
    for name, rows in scopes.items():
        scored = [r for r in rows if r["visual_review"] == "readable" and r["reference_distance_px"] is not None]
        methods = {}
        for method in METHODS:
            err_key = f"{method}_absolute_error_px"
            base_key = "baseline_absolute_error_px"
            methods[method] = dict(
                model_outputs=sum(math.isfinite(r[f"{method}_distance_px"]) for r in rows),
                reported_outputs=sum(r[f"{method}_reported_distance_px"] is not None for r in rows),
                distance=metrics([r[err_key] for r in scored]),
                tip_2d=metrics([r[f"{method}_tip_error_px"] for r in scored]),
                retained_baseline_within_10_px=sum(r[base_key] <= 10 and r[err_key] <= 10 for r in scored),
                new_over_100_px=[r["image"] for r in scored if r[base_key] <= 100 < r[err_key]],
                fixed_over_100_px=[r["image"] for r in scored if r[err_key] <= 100 < r[base_key]],
            )
        result[name] = dict(images=len(rows), scored=len(scored), methods=methods)
    return result


def per_image_csv(records):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for r in records:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue()


def markdown_report(report, records):
    overall = report["all"]
    reviews = Counter(r["visual_review"] for r in records)
    lines = [
        f"# {overall['images']} 张显微图测距测试报告", "",
        "| 方法 | 出数 / 测试 | 最大误差 px | 平均误差 px | P90 px | ≤10 px 张数 | >100 px 张数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, label in METHOD_NAMES.items():
        m = overall["methods"][method]
        d = m["distance"]
        lines.append(
            f"| {label} | {m['reported_outputs']}/{overall['images']} | {d['max_abs_px']:.2f} | "
            f"{d['mean_abs_px']:.2f} | {d['p90_px']:.2f} | "
            f"{d['within_10_px']}/{overall['scored']} | {d['over_100_px']} |"
        )
    lines += [
        "", "## 出数与计分", "",
        f"“出数 / 测试”的分子是通过目视复核并正式给出针尖距离的图数，分母是全部 {overall['images']} 张测试图。"
        f"三种模型对每张图都给出了原始估计。复核发现 {reviews['terminal_outside']} 张针尖出框、"
        f"{reviews['terminal_unresolved']} 张末端不可辨，最终出数 {reviews['readable']} 张。", "",
        f"在正式出数的图中，{overall['scored']} 张有清晰人工参考，其中管内 {report['inside']['scored']} 张、"
        f"露出 {report['exposed']['scored']} 张。其余 {reviews['readable']-overall['scored']} 张只计入出数。", "",
        "逐图误差为预测有符号垂距与人工有符号垂距之差的绝对值，单位为原图像素。"
        "平均误差取算术平均，P90 取线性插值的第 90 百分位数。≤10 与 >100 两列按舍入前的误差计数。", "",
        "逐图表中，各方法的 `*_distance_px` 列保留原始估计，`*_reported_distance_px` 列给出复核后的正式距离。"
        "拒测图的正式距离留空。", "",
        "[逐图读数与误差](per_image.csv) · [完整汇总](summary.json) · [评分脚本](../evaluation/score.py)",
    ]
    return "\n".join(lines) + "\n"


def verify_numbers(a, b, context="summary"):
    if isinstance(b, dict):
        require(isinstance(a, dict) and a.keys() == b.keys(), "Different keys in " + context)
        for k in b:
            verify_numbers(a[k], b[k], context + "." + k)
    elif isinstance(b, float):
        require(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-12), "Score mismatch in " + context)
    else:
        require(a == b, "Mismatch in " + context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Compare with the committed results (default)")
    mode.add_argument("--write", action="store_true", help="Rebuild summary.json, per_image.csv and REPORT.md")
    args = parser.parse_args()
    rows = manifest()
    predictions = json.loads((RESULTS / "predictions.json").read_text(encoding="utf-8"))
    records = compare(rows, predictions)
    report, table = summary(records), per_image_csv(records)
    report_file, table_file = RESULTS / "summary.json", RESULTS / "per_image.csv"
    markdown_file = RESULTS / "REPORT.md"
    markdown = markdown_report(report, records)
    if args.write:
        report_file.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        table_file.write_bytes(table.encode("utf-8"))
        markdown_file.write_bytes(markdown.encode("utf-8"))
    else:
        verify_numbers(json.loads(report_file.read_text(encoding="utf-8")), report)
        require(table_file.read_text(encoding="utf-8") == table, "Mismatch in per_image.csv")
        require(markdown_file.read_text(encoding="utf-8") == markdown, "Mismatch in REPORT.md")
    print(f"Verified {len(rows)} released images and original labels. {len(records)} estimates per method, "
          f"{report['all']['scored']} scoreable.")
    for method, result in report["all"]["methods"].items():
        d = result["distance"]
        print(f"{method}: reported={result['reported_outputs']}/{report['all']['images']}, "
              f"raw_estimates={result['model_outputs']}, "
              f"max={d['max_abs_px']:.2f}, MAE={d['mean_abs_px']:.2f}, "
              f"P90={d['p90_px']:.2f}, <=10={d['within_10_px']}, >100={d['over_100_px']}")


if __name__ == "__main__":
    main()
