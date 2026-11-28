"""Выбор полигона ROI мышью.
Запуск из корня проекта:  python scripts/pick_roi.py            (видео берётся из configuration.yaml)
или                       python scripts/pick_roi.py data/video.mp4
ЛКМ - добавить точку, Z - отменить последнюю, Enter - вывести координаты, Q - выход."""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from src.utils.config import load_config

path = sys.argv[1] if len(sys.argv) > 1 else load_config()["camera"]["source"]
max_w = 1000

cap = cv2.VideoCapture(path)
ok, frame = cap.read()
cap.release()
if not ok:
    sys.exit(f"Не удалось прочитать кадр из {path}")

h, w = frame.shape[:2]
if w > max_w:                                  # уменьшаем только для показа
    frame = cv2.resize(frame, (max_w, int(h * max_w / w)))
h, w = frame.shape[:2]
points: list[tuple[int, int]] = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))


cv2.namedWindow("ROI")
cv2.setMouseCallback("ROI", on_mouse)
while True:
    view = frame.copy()
    for p in points:
        cv2.circle(view, p, 4, (0, 0, 255), -1)
    if len(points) > 1:
        for a, b in zip(points, points[1:] + points[:1]):
            cv2.line(view, a, b, (0, 0, 255), 2)
    cv2.imshow("ROI", view)
    key = cv2.waitKey(20) & 0xFF
    if key == ord("z") and points:
        points.pop()
    elif key in (13, 10):                      # Enter
        print("\n  restricted_zone_1:\n    polygon: [")
        print(",\n".join(f"      [{x / w:.2f}, {y / h:.2f}]" for x, y in points))
        print("    ]\n")
    elif key == ord("q"):
        break
cv2.destroyAllWindows()
