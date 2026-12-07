"""Factory copper-defect sets to one grayscale YOLO tree.

DsPCBSD+ (Guangzhou FastPrint) and PCB-IND (etch-line AOI) keep their official
splits. DsPCBSD+ has no test split; PCB-IND test is written and is not used as
validation. DeepPCB stays out: those frames are already binarized and were the
copper_v0 run.

DsPCBSD+ YOLO ids are the paper order (COCO category id minus one):
short, spur, spurious copper, open, mouse bite, hole breakout, scratch,
foreign object on the conductor, foreign object on the base material.

PCB-IND ids follow data.yaml. copper_burr stays its own class, not spur.

    python -m aoi.nn.prep_copper
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

COPPER_NAMES = [
    "short",
    "open",
    "mouse_bite",
    "spur",
    "burr",
    "spurious_copper",
    "scratch",
    "hole_breakout",
    "missing_copper",
    "foreign_conductor",
    "foreign_base",
    "stain",
]

# Source class index -> COPPER_NAMES index.
DSPC_MAP = {0: 0, 1: 3, 2: 5, 3: 1, 4: 2, 5: 7, 6: 6, 7: 9, 8: 10}
IND_MAP = {0: 2, 1: 8, 2: 6, 3: 5, 4: 4, 5: 11, 6: 0, 7: 1}

SOURCES = (
    ("dspcbsd", "data/raw/dspcbsd/Data_YOLO", ("train", "val"), DSPC_MAP),
    ("pcb-ind", "data/raw/pcb-ind/YOLO", ("train", "val", "test"), IND_MAP),
)


def _rows(label: Path, mapping: dict[int, int], stats: Counter) -> list[str]:
    if not label.exists():
        return []
    rows = []
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        src = int(float(parts[0]))
        cid = mapping.get(src)
        if cid is None:
            raise ValueError(f"{label}: class {src} is not in the map")
        cx, cy, w, h = (float(v) for v in parts[1:5])
        if w <= 0 or h <= 0:
            continue
        rows.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        stats[COPPER_NAMES[cid]] += 1
    return rows


def convert(root: Path, out: Path) -> dict:
    stats: Counter = Counter()
    images = Counter()
    for tag, rel, splits, mapping in SOURCES:
        src = root / rel
        for split in splits:
            idir, ldir = src / "images" / split, src / "labels" / split
            files = sorted(p for p in idir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img_path in files:
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise FileNotFoundError(img_path)
                stem = f"{tag}__{img_path.stem}"
                rows = _rows(ldir / f"{img_path.stem}.txt", mapping, stats)
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows), encoding="utf-8")
                images[f"{tag}/{split}"] += 1
                if not rows:
                    stats[f"empty/{tag}"] += 1
    (out / "classes.txt").write_text("\n".join(COPPER_NAMES) + "\n", encoding="utf-8")
    summary = {"images": dict(images), "boxes": {n: stats[n] for n in COPPER_NAMES},
               "empty": {k: stats[k] for k in stats if k.startswith("empty/")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("data/yolo/copper"))
    a = ap.parse_args(argv)
    summary = convert(a.root, a.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
