"""Detection view that leaves the board visible: hairline boxes, names only on hover and in a side list."""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .classes import NAMES

# Distinct on a grey solder-mask photo. footprint stays red: an empty land is the one to notice.
COLORS = {
    "resistor": "#e23b3b", "capacitor": "#2f9e44", "electrolytic": "#1c7ed6", "ic": "#f59f00",
    "transistor": "#ae3ec9", "diode": "#f76707", "led": "#15aabf", "inductor": "#6741d9",
    "crystal": "#868e96", "footprint": "#c92a2a", "other": "#495057",
}


def _bgr(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def outline_image(gray: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Board plus a 1 px coloured outline per detection. No text: labels belong in the HTML view."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x0, y0, x1, y1, _, cl in det:
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), _bgr(COLORS[NAMES[int(cl)]]), 1)
    return vis


def write_view(out: Path, stem: str, gray: np.ndarray, det: np.ndarray) -> Path:
    """Clean JPEG of the frame and an HTML page: outlines over the photo, label on hover, list by class."""
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{stem}.jpg"), gray, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(out / f"{stem}_det.jpg"), outline_image(gray, det), [cv2.IMWRITE_JPEG_QUALITY, 90])
    h, w = gray.shape[:2]
    items = [{"i": i, "cls": NAMES[int(cl)], "conf": round(float(c), 3),
              "x": round(float(x0), 1), "y": round(float(y0), 1),
              "w": round(float(x1 - x0), 1), "h": round(float(y1 - y0), 1)}
             for i, (x0, y0, x1, y1, c, cl) in enumerate(det)]
    counts = Counter(it["cls"] for it in items)
    chips = "".join(
        f'<button class="chip on" data-cls="{html.escape(n)}" style="--c:{COLORS[n]}">'
        f'<i></i>{n}<b>{counts[n]}</b></button>' for n in NAMES if counts[n])
    rects = "".join(
        f'<rect data-i="{it["i"]}" data-cls="{it["cls"]}" x="{it["x"]}" y="{it["y"]}" '
        f'width="{it["w"]}" height="{it["h"]}" style="stroke:{COLORS[it["cls"]]};fill:{COLORS[it["cls"]]}"/>'
        for it in items)
    rows = "".join(
        f'<li data-i="{it["i"]}" data-cls="{it["cls"]}"><i style="background:{COLORS[it["cls"]]}"></i>'
        f'{it["cls"]}<span>{it["conf"]:.2f}</span></li>'
        for it in sorted(items, key=lambda it: -it["conf"]))
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Детектор: {html.escape(stem)}</title>
<style>
body{{margin:0;font:14px -apple-system,Segoe UI,sans-serif;color:#1c1915;background:#f4f1ea;
display:flex;height:100vh}}
aside{{width:280px;flex:none;overflow:auto;padding:16px;box-sizing:border-box;background:#fff;
border-right:1px solid #e4dfd4}}
aside h1{{font-size:16px;margin:0 0 4px}}
aside p{{margin:0 0 12px;color:#666}}
.chip{{display:flex;align-items:center;gap:8px;width:100%;margin:2px 0;padding:5px 8px;border:1px solid #e4dfd4;
border-radius:6px;background:#fff;cursor:pointer;text-align:left}}
.chip i{{width:12px;height:12px;border-radius:2px;background:var(--c)}}
.chip b{{margin-left:auto}}
.chip.off{{opacity:.35}}
ul{{list-style:none;padding:0;margin:12px 0 0}}
li{{display:flex;align-items:center;gap:8px;padding:4px 8px;border-radius:6px;cursor:pointer}}
li i{{width:8px;height:8px;border-radius:50%}}
li span{{margin-left:auto;color:#888}}
li.on{{background:#f4f1ea}}
main{{flex:1;overflow:auto;padding:16px}}
.stage{{position:relative;display:inline-block;line-height:0}}
.stage img{{max-width:100%;height:auto}}
.stage svg{{position:absolute;inset:0;width:100%;height:100%}}
rect{{fill-opacity:0;stroke-width:1.5;vector-effect:non-scaling-stroke}}
rect:hover,rect.hot{{fill-opacity:.18;stroke-width:2.5}}
rect.hide{{display:none}}
#tip{{position:fixed;display:none;padding:3px 8px;border-radius:4px;background:#1c1915;color:#fff;
font-size:12px;pointer-events:none;z-index:5}}
</style>
<aside>
<h1>{html.escape(stem)}</h1>
<p>{len(items)} деталей · {w}×{h} px. Название — при наведении, рамка не закрывает деталь.</p>
{chips}
<ul>{rows}</ul>
</aside>
<main><div class="stage">
<img src="{html.escape(stem)}.jpg" width="{w}" height="{h}">
<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{rects}</svg>
</div></main>
<div id="tip"></div>
<script>
const tip = document.getElementById('tip');
const rects = [...document.querySelectorAll('rect')];
const rows = [...document.querySelectorAll('li')];
const byI = new Map(rects.map(r => [r.dataset.i, r]));
function show(r, e) {{
  const it = ITEMS[r.dataset.i];
  tip.textContent = it.cls + '  ' + it.conf.toFixed(2);
  tip.style.display = 'block';
  tip.style.left = (e.clientX + 12) + 'px';
  tip.style.top = (e.clientY + 14) + 'px';
}}
rects.forEach(r => {{
  r.addEventListener('mousemove', e => show(r, e));
  r.addEventListener('mouseleave', () => tip.style.display = 'none');
}});
rows.forEach(li => li.addEventListener('mouseenter', () => byI.get(li.dataset.i).classList.add('hot')));
rows.forEach(li => li.addEventListener('mouseleave', () => byI.get(li.dataset.i).classList.remove('hot')));
document.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => {{
  b.classList.toggle('on'); b.classList.toggle('off');
  const on = b.classList.contains('on');
  document.querySelectorAll('[data-cls="' + b.dataset.cls + '"]').forEach(el => {{
    if (el.tagName === 'RECT') el.classList.toggle('hide', !on);
    else if (el.tagName === 'LI') el.style.display = on ? '' : 'none';
  }});
}}));
const ITEMS = {json.dumps({str(it["i"]): it for it in items})};
</script>
</html>"""
    page_path = out / f"{stem}_det.html"
    page_path.write_text(page, encoding="utf-8")
    return page_path
