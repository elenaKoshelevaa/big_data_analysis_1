"""Проверка дыма/огня на видеоролике без окна: когда модель впервые заметила признак,
когда создано событие и какая задержка. Время считается по номеру кадра
и FPS ролика, поэтому не зависит от скорости компьютера.

Примеры (из корня проекта):
  python scripts/measure_hazard.py data/smoke.mp4 --expect smoke --appear 3.5
  python scripts/measure_hazard.py data/steam.mp4 --expect none        # негативный тест: событий быть не должно
--expect: smoke | fire | none
--appear: секунда, когда признак стал виден глазами (нужна для расчёта задержки)"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import cv2


def _find_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / "configs" / "configuration.yaml").exists():
            return p
    raise SystemExit("Не найдена папка проекта: нет configs/configuration.yaml")


ROOT = _find_root()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.analytics.fire_monitor import HazardMonitor  # noqa: E402
from src.inference.detector import Detector            # noqa: E402
from src.utils.config import load_config               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--expect", choices=["smoke", "fire", "none"], required=True)
    ap.add_argument("--appear", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config()
    hz, model = cfg["hazard"], cfg["models"]["active_models"]["fire_smoke"]
    detector = Detector(model["path"], model["conf"])
    monitor = HazardMonitor.from_config(hz)
    every, max_w = max(1, hz["infer_every"]), cfg["camera"].get("max_width", 800)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Не удалось открыть {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    first_seen, event_at, verdicts = {}, {}, Counter()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every == every - 1:                           # тот же ритм, что в main.py
            if frame.shape[1] > max_w:
                frame = cv2.resize(frame, (max_w, int(frame.shape[0] * max_w / frame.shape[1])))
            _, triggers, shown = monitor.update(detector.predict(frame), frame)
            t = idx / fps
            for d, kind, verdict in shown:
                verdicts[(kind, verdict)] += 1
                if verdict == "ok":
                    first_seen.setdefault(kind, t)
            for trig in triggers:
                event_at.setdefault(trig.event_type.replace("_detected", ""), t)
        idx += 1
    cap.release()

    print(f"\nВидео: {args.video}, {idx} кадров, {fps:.1f} FPS, {idx / fps:.1f} с")
    for kind in ("smoke", "fire"):
        parts = [f"{v}={n}" for (k, v), n in sorted(verdicts.items()) if k == kind]
        print(f"[{kind}] детекции: {', '.join(parts) or 'нет'}")
        if kind in first_seen:
            print(f"  первая принятая детекция: {first_seen[kind]:.2f} с")
        if kind in event_at:
            print(f"  событие {kind}_detected:    {event_at[kind]:.2f} с")
            if args.appear is not None and args.expect == kind:
                print(f"  задержка от появления ({args.appear:.1f} с): {event_at[kind] - args.appear:.2f} с"
                      f" (цель для дыма: не более 5 с)")
    if args.expect == "none":
        passed = not event_at
        print("\nНегативный тест:", "PASS (событий нет)" if passed else f"FAIL (ложные события: {sorted(event_at)})")
    else:
        passed = args.expect in event_at
        print(f"\nПозитивный тест ({args.expect}):", "PASS" if passed else "FAIL (событие не создано)")


if __name__ == "__main__":
    main()