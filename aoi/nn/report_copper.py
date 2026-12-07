"""Validation, held-out PCB-IND test, and side-by-side frames for copper_v1.

Reads runs/nn/copper_v1/weights/best.pt. Does not train.

    python -m aoi.nn.report_copper
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from .prep_copper import COPPER_NAMES

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "nn" / "copper_v1"
DATA = ROOT / "data" / "yolo" / "copper"
OUT = ROOT / "nn_results" / "copper_v1"
RU = {
    "short": "замыкание",
    "open": "обрыв",
    "mouse_bite": "вырыв",
    "spur": "выступ",
    "burr": "заусенец",
    "spurious_copper": "лишняя медь",
    "scratch": "царапина",
    "hole_breakout": "прорыв",
    "missing_copper": "пропажа меди",
    "foreign_conductor": "на проводнике",
    "foreign_base": "на текстолите",
    "stain": "пятно",
}
COLORS = [
    (220, 40, 40), (40, 90, 220), (230, 140, 20), (20, 150, 80),
    (140, 40, 180), (20, 160, 170), (180, 80, 40), (80, 80, 200),
    (160, 40, 100), (40, 120, 60), (120, 120, 40), (90, 90, 90),
]


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size)


def _fmt(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def _labels(path: Path, w: int, h: int) -> list[tuple]:
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(float(p[0])), *map(float, p[1:5])
        boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, None))
    return boxes


def _panel(gray: np.ndarray, boxes: list[tuple], title: str, scale: float) -> Image.Image:
    im = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    pic = Image.fromarray(im)
    header = Image.new("RGB", (pic.width, 36), (255, 255, 255))
    draw_h = ImageDraw.Draw(header)
    draw_h.text((8, 6), title, fill=(0, 0, 0), font=_font(20))
    canvas = Image.new("RGB", (pic.width, pic.height + 36), (255, 255, 255))
    canvas.paste(header, (0, 0))
    canvas.paste(pic, (0, 36))
    draw = ImageDraw.Draw(canvas)
    font = _font(15)
    for c, x1, y1, x2, y2, conf in boxes:
        color = COLORS[c % len(COLORS)]
        a, b = x1 * scale, y1 * scale + 36
        d, e = x2 * scale, y2 * scale + 36
        draw.rectangle((a, b, d, e), outline=color, width=2)
        text = RU[COPPER_NAMES[c]]
        if conf is not None:
            text = f"{text} {conf:.2f}".replace(".", ",")
        tw = draw.textlength(text, font=font)
        draw.rectangle((a, max(36, b - 18), a + tw + 4, max(54, b)), fill=color)
        draw.text((a + 2, max(36, b - 18)), text, fill=(255, 255, 255), font=font)
    return canvas


def _side_by_side(gray: np.ndarray, gt: list, pred: list, scale: float) -> Image.Image:
    left, right = _panel(gray, gt, "Разметка", scale), _panel(gray, pred, "Модель", scale)
    gap = 12
    out = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out


def _best_epoch(results: Path) -> dict:
    rows = list(csv.DictReader(results.open(encoding="utf-8")))
    key = "metrics/mAP50-95(B)"
    return max(rows, key=lambda r: float(r[key]))


def _class_rows(metrics) -> list[dict]:
    box = metrics.box
    rows = []
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        rows.append({"name": COPPER_NAMES[int(c)], "p": float(p), "r": float(r), "map50": float(ap50), "map": float(ap)})
    return rows


def _pick(split: str, wanted: int, prefix: str | None = None) -> Path:
    labels = DATA / "labels" / split
    best, score = None, -1.0
    for path in labels.glob("*.txt"):
        if prefix and not path.name.startswith(prefix):
            continue
        area = 0.0
        hit = False
        for line in path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            if int(float(p[0])) == wanted:
                hit = True
                area = max(area, float(p[3]) * float(p[4]))
        if hit and area > score:
            best, score = path, area
    if best is None:
        raise FileNotFoundError(f"no {split} box of class {wanted}")
    return DATA / "images" / split / (best.stem + ".jpg")


def _render(model, out: Path) -> list[dict]:
    specs = [
        ("test", 1, None, "pcb-ind, тест, самый крупный обрыв"),
        ("test", 0, None, "pcb-ind, тест, самое крупное замыкание"),
        ("val", 3, "dspcbsd__", "dspcbsd, проверка, самый крупный выступ"),
    ]
    saved = []
    for split, cls, prefix, note in specs:
        img_path = _pick(split, cls, prefix)
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        gt = _labels(DATA / "labels" / split / (img_path.stem + ".txt"), w, h)
        pred_raw = model.predict(str(img_path), imgsz=640, conf=0.25, verbose=False)[0]
        pred = []
        if pred_raw.boxes is not None:
            for xyxy, c, conf in zip(pred_raw.boxes.xyxy.cpu().numpy(),
                                     pred_raw.boxes.cls.cpu().numpy(),
                                     pred_raw.boxes.conf.cpu().numpy()):
                pred.append((int(c), float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), float(conf)))
        scale = 900 / max(h, w)
        name = img_path.stem + ".jpg"
        _side_by_side(gray, gt, pred, scale).save(out / name, quality=90)
        saved.append({"file": name, "note": note, "gt": len(gt), "pred": len(pred)})
    return saved


def _table(rows: list[dict]) -> str:
    lines = ["| класс | точность | полнота | mAP50 |", "|---|---:|---:|---:|"]
    for row in sorted(rows, key=lambda r: -r["map50"]):
        lines.append(f"| {RU[row['name']]} | {_fmt(row['p'])} | {_fmt(row['r'])} | {_fmt(row['map50'])} |")
    return "\n".join(lines)


def _write_md(out: Path, val: dict, test: dict, best: dict, shots: list[dict]) -> None:
    def head(block: dict) -> str:
        return f"| все классы | {_fmt(block['mp'])} | {_fmt(block['mr'])} | {_fmt(block['map50'])} | {_fmt(block['map'])} |"
    shot_lines = "\n".join(f"- `{s['file']}` — {s['note']}. Рамок в разметке {s['gt']}, у модели {s['pred']}." for s in shots)
    text = f"""# Детектор дефектов меди: `copper_v1.pt`

Цеховые окна DsPCBSD+ и линии травления PCB-IND, серый канал. Обучение: 12 041 кадр. Проверка, по которой выбирались веса: 2 529 кадров (2 051 DsPCBSD+ и 478 PCB-IND). Тест PCB-IND, 478 кадров, в обучение не входил. У DsPCBSD+ отдельного теста нет.

Лучшая эпоха по mAP50-95 на проверке — {best['epoch']}. Веса этой эпохи.

## Проверка

| | точность | полнота | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
{head(val)}

{_table(val['classes'])}

Ориентир плана был mAP50 не ниже 0,70 и полнота обрыва и замыкания не ниже 0,75. Обрыв: полнота {_fmt(next(r['r'] for r in val['classes'] if r['name']=='open'))}. Замыкание: полнота {_fmt(next(r['r'] for r in val['classes'] if r['name']=='short'))}.

## Тест PCB-IND

Этих кадров не было ни в обучении, ни в проверке.

| | точность | полнота | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
{head(test)}

{_table(test['classes'])}

## Кадры

Слева разметка датасета, справа ответ модели. Порог уверенности 0,25. Окна мелкие, на картинке они увеличены.

{shot_lines}

Набор кадров в репозиторий не входит.
"""
    (out / "eval.md").write_text(text, encoding="utf-8")


def _pack(metrics) -> dict:
    box = metrics.box
    return {"mp": float(box.mp), "mr": float(box.mr), "map50": float(box.map50), "map": float(box.map),
            "classes": _class_rows(metrics)}


def main():
    weights = RUN / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"missing {weights}")
    OUT.mkdir(parents=True, exist_ok=True)
    names = {i: n for i, n in enumerate(COPPER_NAMES)}
    test_yaml = RUN.parent / "copper_v1_test.yaml"
    test_yaml.write_text(yaml.safe_dump({
        "train": str((DATA / "images" / "train").resolve()),
        "val": str((DATA / "images" / "test").resolve()),
        "names": names,
    }, allow_unicode=True), encoding="utf-8")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    val_yaml = RUN.parent / "copper_v1_data.yaml"
    val = _pack(model.val(data=str(val_yaml), imgsz=640, batch=16, workers=2, plots=False, verbose=False))
    test = _pack(model.val(data=str(test_yaml), imgsz=640, batch=16, workers=2, plots=True, verbose=False,
                           project=str(RUN.parent), name="copper_v1_test", exist_ok=True))
    shots = _render(model, OUT)
    best = _best_epoch(RUN / "results.csv")
    _write_md(OUT, val, test, best, shots)
    shutil.copy2(RUN / "results.csv", OUT / "results.csv")
    shutil.copy2(RUN / "results.png", OUT / "results.png")
    src_cm = RUN / "confusion_matrix_normalized.png"
    if src_cm.exists():
        shutil.copy2(src_cm, OUT / "confusion_matrix_normalized.png")
    test_cm = RUN.parent / "copper_v1_test" / "confusion_matrix_normalized.png"
    if test_cm.exists():
        shutil.copy2(test_cm, OUT / "confusion_matrix_test.png")
    shutil.copy2(weights, OUT / "copper_v1.pt")
    (OUT / "metrics.json").write_text(json.dumps({"val": val, "test": test, "best_epoch": best["epoch"], "shots": shots},
                                                 indent=2), encoding="utf-8")
    print("REPORT_DONE", OUT)


if __name__ == "__main__":
    main()
