import sys

from ultralytics import YOLO

weights, data = sys.argv[1], sys.argv[2]
model = YOLO(weights)

print("conf | Precision | Recall |   F1   | mAP@0.5 | mAP@0.5:0.95")
for conf in (0.30, 0.50, 0.70):
    m = model.val(data=data, split="test", conf=conf, plots=False, verbose=False)
    p, r = float(m.box.mp), float(m.box.mr)          # усреднено по классам
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    print(f"{conf:.2f} |   {p:.3f}   | {r:.3f}  | {f1:.3f}  |  {m.box.map50:.3f}  |    {m.box.map:.3f}")
