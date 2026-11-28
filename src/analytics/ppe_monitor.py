from __future__ import annotations

from dataclasses import dataclass

from src.analytics.temporal import TemporalConfirm
from src.analytics.zone_monitor import Trigger
from src.inference.types import Detection


@dataclass
class PersonPpe:
    """Состояние СИЗ одного человека (для событий и для интерфейса)."""
    checked: bool = False             # человек достаточно крупный и виден целиком
    helmet: bool = False              # каска найдена на этом кадре
    vest: bool = False                # жилет найден на этом кадре
    helmet_violation: bool = False    # отсутствие каски подтверждено (N из M)
    vest_violation: bool = False


class PpeMonitor:
    """Сопоставляет каски и жилеты (PPE-модель) с людьми (tracker) и формирует нарушения.
    Событие создаётся не по одному кадру, а после подтверждения N из M."""

    def __init__(self, helmet_classes, vest_classes, min_person_height: int = 120,
                 n: int = 5, m: int = 8):
        self.helmet_classes = {c.lower() for c in helmet_classes}
        self.vest_classes = {c.lower() for c in vest_classes}
        self.min_person_height = min_person_height
        self.n, self.m = n, m
        self._confirm: dict[tuple, TemporalConfirm] = {}
        self._active: dict[tuple, bool] = {}

    def update(self, persons: list[Detection], ppe_dets: list[Detection]):
        """Возвращает ({track_id: PersonPpe}, [Trigger])."""
        helmets = [d for d in ppe_dets if d.class_name.lower() in self.helmet_classes]
        vests = [d for d in ppe_dets if d.class_name.lower() in self.vest_classes]
        helmet_owners = self._assign(helmets, persons, zone=(-0.10, 0.40), ref_y=0.12)  # голова
        vest_owners = self._assign(vests, persons, zone=(0.15, 0.80), ref_y=0.45)       # торс

        statuses: dict[int, PersonPpe] = {}
        triggers: list[Trigger] = []
        for p in persons:
            if p.track_id is None:
                continue
            height = p.y2 - p.y1
            if height < self.min_person_height or p.y1 <= 2:   # мал или голова обрезана кадром
                statuses[p.track_id] = PersonPpe()
                continue
            st = PersonPpe(True, p.track_id in helmet_owners, p.track_id in vest_owners)
            for kind, present in (("ppe_helmet_missing", st.helmet), ("ppe_vest_missing", st.vest)):
                key = (kind, p.track_id)
                window = self._confirm.setdefault(key, TemporalConfirm(self.n, self.m))
                confirmed = window.update(not present)            # «нет СИЗ» N раз из M
                if confirmed and not self._active.get(key):
                    triggers.append(Trigger(kind, p))
                self._active[key] = confirmed
                if kind == "ppe_helmet_missing":
                    st.helmet_violation = confirmed
                else:
                    st.vest_violation = confirmed
            statuses[p.track_id] = st
        return statuses, triggers

    @staticmethod
    def _assign(items, persons, zone, ref_y) -> set[int]:
        """Каждая каска/жилет достаётся одному человеку: тому, чья «опорная точка» ближе.
        Это важно, когда люди стоят рядом и их рамки перекрываются."""
        owners: set[int] = set()
        for it in items:
            cx, cy = (it.x1 + it.x2) / 2, (it.y1 + it.y2) / 2
            best, best_d = None, float("inf")
            for p in persons:
                if p.track_id is None:
                    continue
                h = p.y2 - p.y1
                if not (p.x1 <= cx <= p.x2 and p.y1 + zone[0] * h <= cy <= p.y1 + zone[1] * h):
                    continue
                d = ((cx - (p.x1 + p.x2) / 2) ** 2 + (cy - (p.y1 + ref_y * h)) ** 2) ** 0.5
                if d < best_d:
                    best, best_d = p, d
            if best is not None:
                owners.add(best.track_id)
        return owners