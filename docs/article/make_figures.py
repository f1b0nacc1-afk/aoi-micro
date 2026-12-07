"""Рисунки статьи: графики по журналу стенда, детектору и DeepPCB, кадр распознавания."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
INK = "#1c1915"
BLUE = "#1f4e79"
SAND = "#c45c26"
GREEN = "#2f6f4e"
GRID = "#e4dfd4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def bench_bars():
    labels = ["Обнаружение", "Верный класс", "Ложные,\nпартия A", "Ложные,\nпартия B"]
    series = {
        "Базовый контур": [76.4, 59.6, 0.8, 61.1],
        "Зональная модель": [93.3, 87.6, 0.6, 0.8],
        "Отложенные платы": [93.3, 84.3, 1.4, 1.2],
    }
    colors = [SAND, BLUE, GREEN]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + (i - 1) * w, vals, w, label=name, color=colors[i], zorder=2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Процент")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    _style(ax)
    fig.savefig(OUT / "bench_bars.png")
    plt.close()


def per_type():
    # обнаружение / верный класс, итоговая версия стенда
    rows = [
        ("отсутствие", 100, 83), ("сдвиг", 100, 100), ("поворот", 83, 83),
        ("полярность", 100, 86), ("поворот 90°", 100, 100), ("не тот тип", 100, 100),
        ("надгробие", 100, 100), ("на ребре", 100, 100), ("нет пайки", 100, 100),
        ("избыток", 100, 71), ("перемычка", 100, 100), ("шарик", 100, 100),
        ("постороннее", 100, 100), ("скол", 29, 14), ("маркировка", 14, 14),
    ]
    names = [r[0] for r in rows][::-1]
    det = [r[1] for r in rows][::-1]
    cls = [r[2] for r in rows][::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.barh(y + 0.16, det, 0.32, color=BLUE, label="Обнаружен", zorder=2)
    ax.barh(y - 0.16, cls, 0.32, color=SAND, label="Верный класс", zorder=2)
    ax.set_yticks(y, names)
    ax.set_xlabel("Процент")
    ax.set_xlim(0, 112)
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    fig.savefig(OUT / "per_type.png")
    plt.close()


def train_curves():
    path = ROOT / "nn_results" / "det_v0" / "results.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    ep = [int(float(r["epoch"])) for r in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(ep, [float(r["metrics/precision(B)"]) for r in rows], color=BLUE, label="Точность")
    ax.plot(ep, [float(r["metrics/recall(B)"]) for r in rows], color=SAND, label="Полнота")
    ax.plot(ep, [float(r["metrics/mAP50(B)"]) for r in rows], color=GREEN, label="mAP50")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Доля")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3)
    _style(ax)
    fig.savefig(OUT / "train_curves.png")
    plt.close()


def nn_ap():
    public = {
        "резистор": 0.077, "конденсатор": 0.141, "электролит": 0.251, "микросхема": 0.706,
        "транзистор": 0.181, "диод": 0.011, "светодиод": 0.988, "индуктивность": 0.084,
        "пустая посадка": 0.983, "прочее": 0.391,
    }
    synth = {k: 0.995 for k in public if k != "прочее"}
    names = list(public)[::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh(y + 0.16, [synth.get(n, 0) for n in names], 0.32, color=BLUE, label="Синтетика стенда", zorder=2)
    ax.barh(y - 0.16, [public[n] for n in names], 0.32, color=SAND, label="Чужие фотографии", zorder=2)
    ax.set_yticks(y, names)
    ax.set_xlabel("AP50")
    ax.set_xlim(0, 1.05)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=2)
    _style(ax)
    fig.savefig(OUT / "nn_ap.png")
    plt.close()


def deeppcb_class():
    rec = [("микроотверстие", 100), ("выемка", 95.7), ("обрыв", 85.5),
           ("лишняя медь", 73.2), ("замыкание", 66.6), ("выступ", 60.4)]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.barh([r[0] for r in rec][::-1], [r[1] for r in rec][::-1], color=BLUE, zorder=2)
    ax.set_xlabel("Полнота, %")
    ax.set_xlim(0, 112)
    _style(ax)
    fig.savefig(OUT / "deeppcb_class.png")
    plt.close()


def deeppcb_tol():
    # F1 на 80 обучающих кадрах, площадь пятна 8 пикселей
    tol = [0, 1, 2, 3]
    f1 = [0.1354, 0.3569, 0.7438, 0.8404]
    prec = [0.0727, 0.2173, 0.5961, 0.8501]
    rec = [0.9887, 0.9968, 0.9887, 0.8309]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(tol, prec, "o-", color=SAND, label="Точность")
    ax.plot(tol, rec, "o-", color=BLUE, label="Полнота")
    ax.plot(tol, f1, "o-", color=GREEN, label="F1")
    ax.set_xticks(tol)
    ax.set_xlabel("Допуск на край, пиксели")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=3)
    _style(ax)
    fig.savefig(OUT / "deeppcb_tol.png")
    plt.close()


COLORS = {
    "resistor": (60, 60, 220), "capacitor": (40, 160, 50), "electrolytic": (180, 90, 30),
    "ic": (0, 160, 220), "transistor": (180, 60, 180), "diode": (0, 120, 230),
    "led": (180, 180, 0), "inductor": (140, 70, 160), "crystal": (120, 120, 120),
    "footprint": (40, 40, 200), "other": (90, 90, 90),
}
RU = {
    "resistor": "резистор", "capacitor": "конденсатор", "electrolytic": "электролит",
    "ic": "микросхема", "transistor": "транзистор", "diode": "диод", "led": "светодиод",
    "inductor": "индуктивность", "crystal": "кварц", "footprint": "пустая посадка", "other": "прочее",
}


def recognition():
    import sys
    sys.path.insert(0, str(ROOT))
    from aoi.bench.layout import make_design
    from aoi.bench.render import render_board, render_instance
    from aoi.nn.classes import NAMES
    from aoi.nn.detect import detect_tiled
    from ultralytics import YOLO

    rng = np.random.default_rng(3)
    design = make_design(rng, "fig")
    img = render_instance(design, render_board(design), "A", {}, [], rng)
    det = detect_tiled(YOLO(str(ROOT / "nn_results" / "det_v0" / "det_v0.pt")), img, conf=0.25)
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    seen = []
    for x0, y0, x1, y1, _, cl in det:
        name = NAMES[int(cl)]
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), COLORS[name], 2)
        if name not in seen:
            seen.append(name)
    h, w = vis.shape[:2]
    crop = vis[int(h * 0.28):int(h * 0.72), int(w * 0.22):int(w * 0.78)]
    legend = np.full((crop.shape[0], 280, 3), 255, np.uint8)
    y = 28
    for name in seen:
        b, g, r = COLORS[name]
        cv2.rectangle(legend, (16, y - 12), (40, y + 8), (b, g, r), -1)
        cv2.putText(legend, RU[name], (52, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        y += 32
    panel = np.hstack([crop, legend])
    cv2.imwrite(str(OUT / "recognition.png"), panel)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bench_bars()
    per_type()
    train_curves()
    nn_ap()
    deeppcb_class()
    deeppcb_tol()
    recognition()
    print("ok", OUT)


if __name__ == "__main__":
    main()
