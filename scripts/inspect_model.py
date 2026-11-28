# python scripts/inspect_model.py models/spill.pt data/puddle.mp4
# python scripts/inspect_model.py models/spill.pt data/puddle.mp4 --conf 0.05 --every 15 --save

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2


def _find_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / "configs" / "configuration.yaml").exists():
            return p
    return here


ROOT = _find_root()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from ultralytics import YOLO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("video")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.model)
    print(f"\nМодель: {args.model}")
    print(f"Тип задачи (task): {model.task}   (detect = рамки, segment = маски, classify = класс всего кадра)")
    print(f"Классы: {model.names}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Не удалось открыть {args.video}")
    if args.save:
        os.makedirs("debug", exist_ok=True)

    best = defaultdict(float)                    # класс -> максимальная уверенность
    count = defaultdict(int)
    frames = idx = 0
    while frames < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.every == 0:
            if frame.shape[1] > 800:
                frame = cv2.resize(frame, (800, int(frame.shape[0] * 800 / frame.shape[1])))
            res = model.predict(frame, conf=args.conf, verbose=False)[0]
            frames += 1
            if getattr(res, "probs", None) is not None:                   # модель классификации
                name, conf = res.names[res.probs.top1], float(res.probs.top1conf)
                best[name] = max(best[name], conf)
                count[name] += 1
                print(f"кадр {idx:5d}: класс кадра = {name} ({conf:.2f})")
            elif res.boxes is None or len(res.boxes) == 0:
                print(f"кадр {idx:5d}: ничего не найдено")
            else:
                parts = []
                for b in res.boxes:
                    name, conf = res.names[int(b.cls.item())], float(b.conf.item())
                    best[name] = max(best[name], conf)
                    count[name] += 1
                    parts.append(f"{name} {conf:.2f}")
                has_mask = " +маска" if getattr(res, "masks", None) is not None else ""
                print(f"кадр {idx:5d}: {', '.join(parts)}{has_mask}")
            if args.save:
                cv2.imwrite(f"debug/{Path(args.video).stem}_{idx:05d}.jpg", res.plot())
        idx += 1
    cap.release()

    print(f"\nПроверено кадров: {frames}. Итог по классам (макс. уверенность, число детекций):")
    if not best:
        print("  модель не нашла ничего даже при пороге", args.conf)
    for name in sorted(best, key=best.get, reverse=True):
        print(f"  {name}: {best[name]:.2f}, детекций {count[name]}")


if __name__ == "__main__":
    main()