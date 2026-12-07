"""FICS-PCB zips to a compact grayscale YOLO set.

The archives are ZIP64 written on macOS. Python's offsets are wrong past 4 GB, so each
member is checked by its local header and CRC. Only images named in the annotation CSVs
are kept; component crops and the extra light levels are skipped. A zip is deleted only
after that board has been written.

    python -m aoi.nn.prep_fics --delete-zip

Boards s1-s22 train, s23-s27 val, s28-s31 test. s5/s6/s7 stay together in train.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import re
import struct
import zlib
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from zipfile import (
    ZipFile,
    _EndRecData,
    _ECD_LOCATION,
    _ECD_OFFSET,
    _ECD_SIGNATURE,
    _ECD_SIZE,
    sizeEndCentDir64,
    sizeEndCentDir64Locator,
    stringEndArchive64,
)

ROOT = Path(__file__).resolve().parents[2]
FICS_NAMES = ["resistor", "capacitor", "ic", "transistor", "diode", "inductor", "led", "electrolytic"]

TYPE_TO_NAME = {
    "capacitor": "capacitor", "capacitors": "capacitor",
    "resistor": "resistor", "resistors": "resistor",
    "ic": "ic", "ics": "ic",
    "inductor": "inductor", "inductors": "inductor",
    "diode": "diode", "diodes": "diode",
    "transistor": "transistor", "transistors": "transistor",
    "led": "led", "leds": "led",
    "electrolytic": "electrolytic", "electrolytics": "electrolytic",
}


def board_split(n: int) -> str:
    if n >= 28:
        return "test"
    if n >= 23:
        return "val"
    return "train"


def map_type(raw: str) -> str | None:
    key = re.sub(r"[^a-z]", "", raw.lower())
    if "electrolytic" in key:
        return "electrolytic"
    return TYPE_TO_NAME.get(key)


def parse_loc(text: str) -> dict | None:
    text = text.strip()
    try:
        loc = json.loads(text)
    except json.JSONDecodeError:
        try:
            loc = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return None
    return loc if isinstance(loc, dict) else None


def rect_of(loc: dict) -> tuple[float, float, float, float] | None:
    kind = str(loc.get("name", ""))
    if kind == "rect":
        x, y = float(loc["x"]), float(loc["y"])
        w, h = float(loc["width"]), float(loc["height"])
        return x, y, x + w, y + h
    if kind == "polygon":
        xs, ys = loc.get("all_points_x"), loc.get("all_points_y")
        if not xs or not ys:
            return None
        return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
    return None


def concat_of(path: Path) -> int:
    with path.open("rb") as handle:
        endrec = _EndRecData(handle)
    shift = endrec[_ECD_LOCATION] - endrec[_ECD_SIZE] - endrec[_ECD_OFFSET]
    if endrec[_ECD_SIGNATURE] == stringEndArchive64:
        shift -= sizeEndCentDir64 + sizeEndCentDir64Locator
    return shift


def locate(handle, info, shift: int, size: int) -> int | None:
    low = info.header_offset - shift
    for base in (0, 1 << 32, 1 << 33):
        off = low + base
        if 0 <= off + 30 <= size:
            handle.seek(off)
            if handle.read(4) == b"PK\x03\x04":
                return off
    return None


def read_member(zf: ZipFile, info, handle, shift: int, size: int) -> bytes:
    try:
        data = zf.read(info)
        if (zlib.crc32(data) & 0xFFFFFFFF) == (info.CRC & 0xFFFFFFFF):
            return data
    except (zipfile.BadZipFile, OSError, zlib.error):
        data = b""
    off = locate(handle, info, shift, size)
    if off is None:
        raise zipfile.BadZipFile(info.filename)
    handle.seek(off)
    local = handle.read(30)
    method = struct.unpack_from("<H", local, 8)[0]
    name_len, extra_len = struct.unpack_from("<HH", local, 26)
    handle.seek(off + 30 + name_len + extra_len)
    comp = handle.read(info.compress_size)
    if len(comp) != info.compress_size:
        raise zipfile.BadZipFile(f"short {info.filename}")
    if method == 0:
        data = comp
    elif method == 8:
        data = zlib.decompress(comp, -15)
    else:
        raise zipfile.BadZipFile(f"method {method} {info.filename}")
    if (zlib.crc32(data) & 0xFFFFFFFF) != (info.CRC & 0xFFFFFFFF):
        raise zipfile.BadZipFile(f"crc {info.filename}")
    return data


def load_boxes(text: str) -> dict[str, list[tuple[str, float, float, float, float]]]:
    grouped: dict[str, list] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(text)):
        name = (row.get("image_name") or "").strip()
        kind = map_type(row.get("component_type") or "")
        loc = parse_loc(row.get("component_location") or "")
        if not name or kind is None or loc is None:
            continue
        box = rect_of(loc)
        if box is None:
            continue
        grouped[name].append((kind, *box))
    return grouped


def save_image(data: bytes, boxes: list, dest_img: Path, dest_lbl: Path, long_side: int) -> int:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = min(1.0, long_side / max(height, width))
    if scale < 1:
        gray = cv2.resize(gray, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)
        height, width = gray.shape
    kept = []
    for kind, x0, y0, x1, y1 in boxes:
        x0, x1 = sorted((x0 * scale, x1 * scale))
        y0, y1 = sorted((y0 * scale, y1 * scale))
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2:
            continue
        cx = min(max((x0 + x1) / 2 / width, 0), 1)
        cy = min(max((y0 + y1) / 2 / height, 0), 1)
        kept.append(f"{FICS_NAMES.index(kind)} {cx:.6f} {cy:.6f} {min(bw / width, 1):.6f} {min(bh / height, 1):.6f}")
    if not kept:
        return 0
    dest_img.parent.mkdir(parents=True, exist_ok=True)
    dest_lbl.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest_img), gray, [cv2.IMWRITE_JPEG_QUALITY, 90])
    dest_lbl.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return len(kept)


def convert_zip(path: Path, out: Path, long_side: int, delete_zip: bool) -> dict:
    board = int(path.stem[1:])
    split = board_split(board)
    shift = concat_of(path)
    size = path.stat().st_size
    written = boxes = missing = 0
    seen = Counter()
    with ZipFile(path) as zf, path.open("rb") as handle:
        infos = [i for i in zf.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
        images = {}
        for info in infos:
            rel = info.filename.replace("\\", "/")
            if "/components/" in rel or not rel.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg")):
                continue
            images.setdefault(Path(rel).name.lower(), info)
        grouped = defaultdict(list)
        for info in infos:
            rel = info.filename.replace("\\", "/")
            if "/annotation/" not in rel or not rel.endswith(".csv"):
                continue
            for name, items in load_boxes(read_member(zf, info, handle, shift, size).decode("utf-8", "replace")).items():
                grouped[name].extend(items)
        for image_name, items in grouped.items():
            info = images.get(image_name.lower())
            stem = f"s{board}__{Path(image_name).stem}"
            dest_img = out / "images" / split / f"{stem}.jpg"
            dest_lbl = out / "labels" / split / f"{stem}.txt"
            if dest_img.exists() and dest_lbl.exists() and dest_img.stat().st_size > 0:
                written += 1
                for line in dest_lbl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        boxes += 1
                        seen[FICS_NAMES[int(line.split()[0])]] += 1
                continue
            if info is None:
                missing += 1
                continue
            n = save_image(read_member(zf, info, handle, shift, size), items, dest_img, dest_lbl, long_side)
            if n:
                written += 1
                boxes += n
                for kind, *_ in items:
                    seen[kind] += 1
    if delete_zip and written:
        path.unlink()
    return {"board": board, "split": split, "images": written, "boxes": boxes, "missing": missing,
            "classes": dict(seen), "deleted": bool(delete_zip and written)}


def write_summary(out: Path, rows: list[dict]) -> None:
    counts = Counter()
    images = Counter()
    for row in rows:
        images[row["split"]] += row["images"]
        for name, n in row["classes"].items():
            counts[name] += n
    names = list(FICS_NAMES)
    (out / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    summary = {"images": dict(images), "boxes": dict(counts), "classes": names, "boards": rows}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"images {dict(images)} boxes {dict(counts)} classes {names}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data" / "raw" / "fics-pcb")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "yolo" / "fics")
    ap.add_argument("--long-side", type=int, default=1600)
    ap.add_argument("--delete-zip", action="store_true")
    ap.add_argument("--only", nargs="*", type=int)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    zips = sorted(a.src.glob("s*.zip"), key=lambda p: int(p.stem[1:]))
    if a.only:
        want = set(a.only)
        zips = [p for p in zips if int(p.stem[1:]) in want]
    rows = []
    for path in zips:
        print(f"start {path.name} {path.stat().st_size / 1e9:.2f} GB", flush=True)
        try:
            row = convert_zip(path, a.out, a.long_side, a.delete_zip)
        except (zipfile.BadZipFile, OSError, zlib.error, KeyError, ValueError) as exc:
            row = {"board": int(path.stem[1:]), "split": board_split(int(path.stem[1:])),
                   "images": 0, "boxes": 0, "missing": -1, "classes": {}, "deleted": False, "error": str(exc)}
        rows.append(row)
        print(f"s{row['board']}: images {row['images']} boxes {row['boxes']} missing {row['missing']} "
              f"deleted {row['deleted']}" + (f" ERROR {row['error']}" if row.get("error") else ""), flush=True)
        write_summary(a.out, rows)
    train_n = sum(r["images"] for r in rows if r["split"] == "train")
    val_n = sum(r["images"] for r in rows if r["split"] == "val")
    failed = [r["board"] for r in rows if r.get("error") or r["images"] == 0]
    if failed:
        print(f"boards with no images: {failed}", flush=True)
    return 0 if train_n and val_n else 1


if __name__ == "__main__":
    raise SystemExit(main())
