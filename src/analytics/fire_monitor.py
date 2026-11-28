from __future__ import annotations

from dataclasses import dataclass

import cv2

from src.analytics.temporal import TemporalConfirm
from src.analytics.zone_monitor import Trigger
from src.inference.types import Detection


@dataclass
class HazardState:
    """Состояние дыма или огня (для событий и для интерфейса)."""
    present: bool = False        # на этом кадре найдено (после всех фильтров)
    confirmed: bool = False      # подтверждено N из M
    confidence: float = 0.0


class HazardMonitor:
    """Дым и огонь. Отличие от человека: у них нет Track ID, поэтому подтверждение считается
    по классу целиком. Ложные срабатывания подавляются четырьмя слоями:
    порог confidence, минимальная площадь, проверка цвета для огня, подтверждение N из M."""

    def __init__(self, smoke_classes, fire_classes, smoke_conf=0.4, fire_conf=0.5,
                 smoke_n=4, smoke_m=6, fire_n=3, fire_m=5,
                 min_area_ratio=0.002, fire_color_ratio=0.08):
        self._classes = {"smoke": {c.lower() for c in smoke_classes},
                         "fire": {c.lower() for c in fire_classes}}
        self._conf = {"smoke": smoke_conf, "fire": fire_conf}
        self._window = {"smoke": TemporalConfirm(smoke_n, smoke_m),
                        "fire": TemporalConfirm(fire_n, fire_m)}
        self._active = {"smoke": False, "fire": False}
        self._last_best: dict[str, Detection | None] = {"smoke": None, "fire": None}
        self.min_area_ratio = min_area_ratio
        self.fire_color_ratio = fire_color_ratio

    @classmethod
    def from_config(cls, cfg: dict) -> "HazardMonitor":
        s, f = cfg["smoke"], cfg["fire"]
        return cls(cfg["smoke_classes"], cfg["fire_classes"],
                   s["confidence"], f["confidence"],
                   s["temporal_n"], s["temporal_m"], f["temporal_n"], f["temporal_m"],
                   cfg.get("min_area_ratio", 0.002), f.get("color_ratio", 0.08))

    def update(self, dets: list[Detection], frame):
        """Возвращает ({'smoke': HazardState, 'fire': HazardState}, [Trigger],
        [(детекция, вид, вердикт)]). Вердикт: ok, low_conf, too_small, not_fire_color."""
        h, w = frame.shape[:2]
        states: dict[str, HazardState] = {}
        triggers: list[Trigger] = []
        shown: list[tuple[Detection, str, str]] = []

        for kind in ("smoke", "fire"):
            best: Detection | None = None
            for d in dets:
                if d.class_name.lower() not in self._classes[kind]:
                    continue
                verdict = self._verdict(kind, d, w, h, frame)
                shown.append((d, kind, verdict))
                if verdict == "ok" and (best is None or d.confidence > best.confidence):
                    best = d
            if best is not None:
                self._last_best[kind] = best
            confirmed = self._window[kind].update(best is not None)
            if confirmed and not self._active[kind]:                 # только момент подтверждения
                triggers.append(Trigger(f"{kind}_detected", self._last_best[kind]))
            self._active[kind] = confirmed
            states[kind] = HazardState(best is not None, confirmed, best.confidence if best else 0.0)
        return states, triggers, shown

    def _verdict(self, kind, d, w, h, frame) -> str:
        if d.confidence < self._conf[kind]:
            return "low_conf"
        if (d.x2 - d.x1) * (d.y2 - d.y1) < self.min_area_ratio * w * h:
            return "too_small"                                      # лампочка, искра вдали
        if kind == "fire" and self.fire_color_ratio > 0 and self._fire_color(frame, d) < self.fire_color_ratio:
            return "not_fire_color"                                 # фары, сварка, белый свет
        return "ok"

    @staticmethod
    def _fire_color(frame, d: Detection) -> float:
        """Доля пикселей рамки «цвета пламени»: оранжево-жёлтые, насыщенные и яркие.
        У белых ламп и солнца насыщенность низкая, у дуги сварки и фар цвет белый или синий."""
        h, w = frame.shape[:2]
        crop = frame[max(d.y1, 0):min(d.y2, h), max(d.x1, 0):min(d.x2, w)]
        if crop.size == 0:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 90, 150), (35, 255, 255)) | cv2.inRange(hsv, (170, 90, 150), (179, 255, 255))
        return float(mask.mean() / 255.0)