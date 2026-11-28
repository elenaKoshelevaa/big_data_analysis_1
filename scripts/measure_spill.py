"""Проверка разлива на видеоролике без окна (тесты T-14 и T-15).
Примеры (из корня проекта):
  python scripts/measure_spill.py data/spill.mp4 --expect spill      # пятно есть: событие должно появиться
  python scripts/measure_spill.py data/puddle.mp4 --expect none      # лужа/мокрый бетон: события быть не должно
--appear: секунда, когда пятно стало видно глазами (для расчёта задержки)"""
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

from src.analytics.spill_monitor import SpillMonitor  # noqa: E402
from src.inference.seg_detector import SegDetector    # noqa: E402
from src.utils.config import load_config              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--expect", choices=["spill", "none"], required=True)
    ap.add_argument("--appear", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config()
    model = cfg["models"]["active_models"]["spill"]
    detector = SegDetector(model["path"], model.get("conf", 0.4))
    monitor = SpillMonitor.from_config(cfg["spill"])
    every, max_w = max(1, cfg["spill"]["infer_every"]), cfg["camera"].get("max_width", 800)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Не удалось открыть {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    first_seen = event_at = None
    verdicts, idx = Counter(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every == every - 1:
            if frame.shape[1] > max_w:
                frame = cv2.resize(frame, (max_w, int(frame.shape[0] * max_w / frame.shape[1])))
            h, w = frame.shape[:2]
            _, triggers, shown = monitor.update(detector.predict(frame), w, h)
            t = idx / fps
            for _, _, verdict in shown:
                verdicts[verdict] += 1
                if verdict == "ok" and first_seen is None:
                    first_seen = t
            if triggers and event_at is None:
                event_at = t
        idx += 1
    cap.release()

    print(f"\nВидео: {args.video}, {idx} кадров, {fps:.1f} FPS, {idx / fps:.1f} с")
    print("Детекции:", ", ".join(f"{k}={v}" for k, v in sorted(verdicts.items())) or "нет")
    if first_seen is not None:
        print(f"Первая принятая детекция: {first_seen:.2f} с")
    if event_at is not None:
        print(f"Событие spill_detected:   {event_at:.2f} с")
        if args.appear is not None:
            print(f"Задержка от появления ({args.appear:.1f} с): {event_at - args.appear:.2f} с")
    if args.expect == "none":
        print("\nНегативный тест (T-15):", "PASS (события нет)" if event_at is None else "FAIL (ложное событие)")
    else:
        print("\nПозитивный тест (T-14):", "PASS" if event_at is not None else "FAIL (событие не создано)")


if __name__ == "__main__":
    main()