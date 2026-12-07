"""DeepPCB tested images to YOLO. Official trainval/test split, grayscale left as-is.

The pictures are real bare-board photos, already aligned and binarized. Some defects were
drawn in by the dataset authors. Templates are not copied: they have no boxes.

    python -m aoi.nn.prep_deeppcb data/raw/deeppcb --out data/yolo/deeppcb
"""
from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import cv2

CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def _yolo_line(box: tuple, w: int, h: int) -> str:
    x1, y1, x2, y2, kind = box
    cls = kind - 1
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def convert(src: Path, out: Path) -> Counter:
    counts = Counter()
    for split, list_name in (("train", "trainval.txt"), ("val", "test.txt")):
        stems = (src / "ImageSets" / list_name).read_text().split()
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for name in stems:
            src_img = src / "images" / name
            im = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise FileNotFoundError(src_img)
            h, w = im.shape
            lines = []
            stem = Path(name).stem.removesuffix("_test")
            raw = src / "annotations_raw" / (stem + ".txt")
            for row in raw.read_text().splitlines():
                if not row.strip():
                    continue
                x1, y1, x2, y2, kind = [int(float(v)) for v in row.replace(",", " ").split()]
                x1, x2 = sorted((x1, x2))
                y1, y2 = sorted((y1, y2))
                if kind < 1 or kind > len(CLASSES) or x2 <= x1 or y2 <= y1:
                    raise ValueError(f"{raw}: {row}")
                lines.append(_yolo_line((x1, y1, x2, y2, kind), w, h))
                counts[CLASSES[kind - 1]] += 1
            shutil.copy2(src_img, img_dir / name)
            (lbl_dir / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts[split] += 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/yolo/deeppcb"))
    a = ap.parse_args(argv)
    counts = convert(a.src, a.out)
    print(dict(counts))


if __name__ == "__main__":
    main()
