"""Golden-difference defectoscopy on the public DeepPCB test split (real bare-board photos).

Images are already aligned and binarized by the dataset authors. The detector is the same idea as
the board variation model: pixels that differ from the defect-free template, without CAD and
without a trained network. Class of the copper defect is not predicted.

    python -m aoi.nn.deeppcb_eval data/raw/deeppcb --out docs/article/figures
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}


def defect_mask(test: np.ndarray, temp: np.ndarray, tol: int) -> np.ndarray:
    """Copper that the other image cannot explain inside a tol-pixel envelope.
    tol = 0 is a raw XOR; tol > 0 ignores an edge shift of that many pixels, the same role as
    edge_tol in the assembled-board inspector."""
    tb, gb = (test > 127).astype(np.uint8), (temp > 127).astype(np.uint8)
    if tol:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        extra, missing = tb & ~cv2.dilate(gb, k), gb & ~cv2.dilate(tb, k)
    else:
        extra, missing = tb & ~gb, gb & ~tb
    return extra | missing


def boxes_of(mask: np.ndarray, min_area: int) -> list:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def load_gt(path: Path) -> list:
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        x1, y1, x2, y2, t = [int(float(v)) for v in line.replace(",", " ").split()]
        out.append((min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1), t))
    return out


def _overlap(pred, gt) -> tuple:
    ax, ay, aw, ah = pred
    bx, by, bw, bh = gt
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / (aw * ah + 1e-9), inter / (bw * bh + 1e-9)


def _match(pred, gt, mode: str):
    """mode 'iou': intersection-over-union >= 0.3.
    mode 'in': a blob counts if at least half of it lies inside the annotation, or it covers
    >= 20% of the annotation. DeepPCB boxes include a margin around a thin copper change, so a
    tight photometric blob can sit inside the box and still have a low IoU."""
    per = defaultdict(lambda: {"n": 0, "hit": 0})
    used, tp = set(), 0

    def ok(p, g):
        if mode == "iou":
            return iou(p, g[:4]) >= 0.3
        ip, ig = _overlap(p, g[:4])
        return ip >= 0.5 or ig >= 0.2

    def score(p, g):
        return iou(p, g[:4]) if mode == "iou" else max(_overlap(p, g[:4]))

    for g in gt:
        per[CLASSES[g[4]]]["n"] += 1
        j = max((i for i in range(len(pred)) if i not in used),
                key=lambda i: score(pred[i], g), default=None)
        if j is not None and ok(pred[j], g):
            used.add(j)
            per[CLASSES[g[4]]]["hit"] += 1
            tp += 1
    return tp, len(pred) - len(used), per


def _pairs(root: Path, split: str, limit: int | None, tol: int, min_area: int):
    stems = [s.strip() for s in (root / "ImageSets" / f"{split}.txt").read_text().splitlines() if s.strip()]
    if limit:
        stems = stems[:limit]
    packed, example = [], None
    for name in stems:
        stem = name.replace("_test.jpg", "").replace(".jpg", "")
        test = cv2.imread(str(root / "images" / f"{stem}_test.jpg"), cv2.IMREAD_GRAYSCALE)
        temp = cv2.imread(str(root / "templates" / f"{stem}_temp.jpg"), cv2.IMREAD_GRAYSCALE)
        if test is None or temp is None:
            continue
        gt = load_gt(root / "annotations_raw" / f"{stem}.txt")
        pred = boxes_of(defect_mask(test, temp, tol), min_area)
        packed.append((pred, gt))
        if example is None and any(CLASSES[t] == "short" for *_, t in gt):
            example = (test, temp, defect_mask(test, temp, tol), pred, gt, stem)
    return packed, example


def evaluate(root: Path, min_area: int, tol: int = 0, split: str = "test",
             limit: int | None = None) -> dict:
    packed, example = _pairs(root, split, limit, tol, min_area)
    modes = {}
    n_gt = 0
    for mode in ("in", "iou"):
        tp = fp = n_gt = 0
        per = defaultdict(lambda: {"n": 0, "hit": 0})
        for pred, gt in packed:
            tpi, fpi, peri = _match(pred, gt, mode)
            tp += tpi
            fp += fpi
            n_gt += len(gt)
            for k, v in peri.items():
                per[k]["n"] += v["n"]
                per[k]["hit"] += v["hit"]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(n_gt, 1)
        modes[mode] = {"precision": round(prec, 4), "recall": round(rec, 4),
                       "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
                       "tp": tp, "fp": fp,
                       "per_class": {k: round(v["hit"] / max(v["n"], 1), 4) for k, v in sorted(per.items())}}
    return {"n_images": len(packed), "n_gt": n_gt, "tol_px": tol, "min_area_px": min_area,
            "modes": modes, "_example": example}


def tune(root: Path, n: int = 80) -> dict:
    """Pick (tol, min_area) by the containment F1 on the first n train images. Test is not used."""
    grid = []
    for tol in (0, 1, 2, 3):
        for area in (4, 8, 20):
            cell = evaluate(root, area, tol, split="trainval", limit=n)["modes"]["in"]
            grid.append({"tol_px": tol, "min_area_px": area, "f1": cell["f1"],
                         "precision": cell["precision"], "recall": cell["recall"]})
    best = max(grid, key=lambda c: (c["f1"], c["precision"]))
    return {"n_tune": n, "criterion": "containment", "grid": grid, "chosen": best}


def save_example(example, path: Path):
    test, temp, mask, pred, gt, _ = example
    diff = (mask * 255).astype(np.uint8)
    panel = np.hstack([temp, test, diff])
    vis = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
    w = test.shape[1]
    for x, y, bw, bh in pred:
        cv2.rectangle(vis, (w + x, y), (w + x + bw, y + bh), (40, 40, 220), 1)
    for x, y, bw, bh, t in gt:
        cv2.rectangle(vis, (2 * w + x, y), (2 * w + x + bw, y + bh), (40, 180, 40), 1)
    cv2.imwrite(str(path), vis)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/article/figures"))
    ap.add_argument("--tune", type=int, default=80)
    a = ap.parse_args(argv)
    sel = tune(a.root, a.tune)
    chosen = sel["chosen"]
    res = evaluate(a.root, chosen["min_area_px"], tol=chosen["tol_px"])
    example = res.pop("_example")
    res["tune"] = sel
    a.out.mkdir(parents=True, exist_ok=True)
    if example:
        save_example(example, a.out / "deeppcb_diff.png")
    (a.out / "deeppcb_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
