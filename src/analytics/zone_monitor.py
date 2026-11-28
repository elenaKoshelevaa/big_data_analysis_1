from __future__ import annotations

from dataclasses import dataclass

from src.analytics.temporal import TemporalConfirm
from src.inference.types import Detection
from src.zones.geometry import bottom_center, point_in_polygon, to_pixels

VEHICLES = ("car", "truck", "bus")


@dataclass
class Trigger:
    """Результат аналитики: «по этому объекту надо создать событие»."""
    event_type: str
    detection: Detection


class ZoneMonitor:
    """Аналитический слой: детекции с Track ID + ROI + подтверждение N из M.
    Сам события не создаёт и ничего не сохраняет: это работа Event Engine."""

    def __init__(self, polygon_norm, person_conf: float, vehicle_conf: float,
                 n: int = 3, m: int = 5):
        self.polygon_norm = polygon_norm
        self.person_conf = person_conf
        self.vehicle_conf = vehicle_conf
        self.n, self.m = n, m
        self._confirm: dict[tuple, TemporalConfirm] = {}   # (тип, track_id) -> окно N из M
        self._active: dict[tuple, bool] = {}               # подтверждение уже сработало
        self._seen_people: set[int] = set()

    def update(self, detections: list[Detection], width: int, height: int):
        """Возвращает (полигон в пикселях, [(детекция, внутри ROI)], [Trigger])."""
        zone = to_pixels(self.polygon_norm, width, height)
        rows: list[tuple[Detection, bool]] = []
        triggers: list[Trigger] = []

        for det in detections:
            inside = point_in_polygon(bottom_center(det), zone)
            rows.append((det, inside))
            if det.track_id is None:
                continue                      # без Track ID временной логики нет

            if det.class_name == "person" and det.confidence >= self.person_conf:
                if det.track_id not in self._seen_people:
                    self._seen_people.add(det.track_id)
                    triggers.append(Trigger("person_detected", det))
                self._zone_rule("person_in_restricted_zone", det, inside, triggers)
            elif det.class_name in VEHICLES and det.confidence >= self.vehicle_conf:
                self._zone_rule("vehicle_in_restricted_zone", det, inside, triggers)

        return zone, rows, triggers

    def _zone_rule(self, event_type, det, inside, triggers):
        key = (event_type, det.track_id)
        window = self._confirm.setdefault(key, TemporalConfirm(self.n, self.m))
        confirmed = window.update(inside)
        if confirmed and not self._active.get(key):    # только момент подтверждения
            triggers.append(Trigger(event_type, det))
        self._active[key] = confirmed
