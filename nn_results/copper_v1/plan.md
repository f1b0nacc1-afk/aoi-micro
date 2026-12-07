# copper_v1

Обучение закончено, цифры и кадры в `eval.md`. Команда ниже — та, которой прогон был запущен.

Дефекты меди на цеховых окнах. Два источника, один список классов, серый канал. DeepPCB сюда не входит: те кадры уже бинарные, на них обучен `copper_v0`.

| источник | train | val | test |
|---|---:|---:|---:|
| DsPCBSD+ | 8208 | 2051 | нет своего теста |
| PCB-IND | 3833 | 478 | 478, в обучение и в val не входит |
| вместе | 12041 | 2529 | 478 |

127 кадров PCB-IND без рамки оставлены пустыми: это нормальные окна.

Классы в порядке id: short, open, mouse_bite, spur, burr, spurious_copper, scratch, hole_breakout, missing_copper, foreign_conductor, foreign_base, stain. Заусенец PCB-IND (`copper_burr`) — отдельный класс `burr`, не смешан с `spur`.

Ориентир, к которому имело смысл идти в плане: mAP50 на val не ниже 0,70, полнота open и short не ниже 0,75. Val на три четверти состоит из DsPCBSD+, поэтому после обучения отдельно прогнать test PCB-IND.

Запуск из корня репозитория, бюджет 7 часов. Прогон остановился сам на эпохе 198, лучшие веса — эпоха 168.

```
.\.venv\Scripts\python.exe -m aoi.nn.train --data data/yolo/copper --name copper_v1 --imgsz 640 --batch 16 --epochs 200 --patience 30 --time 7 --workers 2 --classes short open mouse_bite spur burr spurious_copper scratch hole_breakout missing_copper foreign_conductor foreign_base stain
```

Если 10 ГБ видеопамяти не хватит, тот же запуск с `--batch 8`.

Дальше по плану, ещё не готовилось: детектор деталей `det_v1` (публичные фото и синтетика, длинная сторона 1024) и затем пайка `solder_v0`.
