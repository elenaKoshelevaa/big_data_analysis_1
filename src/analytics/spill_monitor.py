from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from src.analytics.fire_monitor import HazardState
from src.analytics.zone_monitor import Trigger
from src.inference.types import Detection


def iou(a: tuple, b: tuple) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SpillMonitor:
    """Разлив (исследовательская функция F-08). Пятно жидкости неподвижно, а типичные ложные
    срабатывания (тени, отражения, блики на мокром бетоне, проезжающая техника) смещаются.
    Поэтому, кроме порога, площади и подтверждения N из M, требуется, чтобы пятно
    оставалось на месте: рамки в окне должны пересекаться (IoU)."""

    def __init__(self, spill_classes, confidence=0.5, min_area_ratio=0.01,
                 n=4, m=6, iou_min=0.3):
        self.classes = {c.lower() for c in spill_classes}
        self.confidence = confidence
        self.min_area_ratio = min_area_ratio
        self.n, self.iou_min = n, iou_min
        self._boxes: deque = deque(maxlen=m)       # рамка лучшей детекции или None
        self._active = False
        self._last_best: Detection | None = None

    def update(self, dets: list[Detection], width: int, height: int):
        """Возвращает (HazardState, [Trigger], [(детекция, 'spill', вердикт)]).
        Вердикт: ok, low_conf, too_small."""
        shown, best = [], None
        for d in dets:
            if d.class_name.lower() not in self.classes:
                continue
            verdict = self._verdict(d, width, height)
            shown.append((d, "spill", verdict))
            if verdict == "ok" and (best is None or d.confidence > best.confidence):
                best = d
        if best is not None:
            self._last_best = best
        self._boxes.append((best.x1, best.y1, best.x2, best.y2) if best else None)

        confirmed = self._stable_count() >= self.n and len(self._boxes) == self._boxes.maxlen
        triggers = []
        if confirmed and not self._active:
            triggers.append(Trigger("spill_detected", self._last_best))
        self._active = confirmed
        return HazardState(best is not None, confirmed, best.confidence if best else 0.0), triggers, shown

    def _stable_count(self) -> int:
        """Сколько детекций в окне пересекаются с самой свежей: пятно осталось на месте."""
        boxes = [b for b in self._boxes if b is not None]
        if not boxes:
            return 0
        latest = boxes[-1]
        return sum(1 for b in boxes if iou(b, latest) >= self.iou_min)

    def _verdict(self, d: Detection, w: int, h: int) -> str:
        if d.confidence < self.confidence:
            return "low_conf"
        area = (cv2.contourArea(np.array(d.mask, np.int32)) if d.mask and len(d.mask) >= 3
                else (d.x2 - d.x1) * (d.y2 - d.y1))
        if area < self.min_area_ratio * w * h:
            return "too_small"                      # капля, мелкое пятно
        return "ok"

    @classmethod
    def from_config(cls, cfg: dict) -> "SpillMonitor":
        return cls(cfg["classes"], cfg["confidence"], cfg["min_area_ratio"],
                   cfg["temporal_n"], cfg["temporal_m"], cfg.get("iou_min", 0.3))