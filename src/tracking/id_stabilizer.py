from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import cv2
import numpy as np

from src.inference.types import Detection

logger = logging.getLogger(__name__)


@dataclass
class _Track:
    class_name: str
    box: tuple[int, int, int, int]     # последнее положение
    last_frame: int                    # когда объект видели в последний раз
    hist: np.ndarray | None            # «внешний вид»: цветовая гистограмма


class IdStabilizer:
    """Надстройка над трекером: возвращает старый номер, если объект получил новый
    (его загородили, он ушёл за кадр и вернулся). Новый id считается «вернувшимся», если
    недавно пропал объект того же класса, который похож по цвету и находится рядом.
    Заодно нумерует объекты 1, 2, 3... по порядку, поэтому номера получаются небольшими."""

    def __init__(self, max_gap_frames: int = 150, similarity_threshold: float = 0.6,
                 strict_similarity: float = 0.85):
        self.max_gap = max_gap_frames
        self.sim_thr = similarity_threshold        # похожесть цвета, если объект рядом
        self.sim_strict = strict_similarity        # похожесть цвета, если он появился в другом месте
        self._frame = 0
        self._next_id = 1
        self._alias: dict[int, int] = {}           # номер трекера -> наш стабильный номер
        self._tracks: dict[int, _Track] = {}       # стабильный номер -> последнее состояние

    def update(self, detections: list[Detection], frame) -> list[Detection]:
        self._frame += 1
        hists = [self._hist(frame, d) for d in detections]

        used: set[int] = set()                     # стабильные номера, уже занятые в этом кадре
        pending: list[int] = []
        for i, det in enumerate(detections):
            if det.track_id is None:
                continue
            if det.track_id in self._alias:
                used.add(self._alias[det.track_id])
            else:
                pending.append(i)                  # трекер выдал новый номер

        for i in pending:                          # не вернулся ли кто-то из недавно пропавших?
            det = detections[i]
            sid = self._find_lost(det, hists[i], used)
            if sid is None:
                sid, self._next_id = self._next_id, self._next_id + 1
            else:
                logger.info("ID restored: tracker id %s -> %s (%s)", det.track_id, sid, det.class_name)
            self._alias[det.track_id] = sid
            used.add(sid)

        out: list[Detection] = []
        for i, det in enumerate(detections):
            if det.track_id is None:
                out.append(det)
                continue
            sid = self._alias[det.track_id]
            old, hist = self._tracks.get(sid), hists[i]
            if old is not None and old.hist is not None:
                hist = old.hist if hist is None else (0.7 * old.hist + 0.3 * hist).astype(np.float32)
            self._tracks[sid] = _Track(det.class_name, (det.x1, det.y1, det.x2, det.y2),
                                       self._frame, hist)
            out.append(replace(det, track_id=sid))

        self._forget_old()
        return out

    def _find_lost(self, det: Detection, hist, used: set[int]) -> int | None:
        cx, cy = (det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2
        h_new = max(det.y2 - det.y1, 1)
        best_sid, best_score = None, float("-inf")
        for sid, tr in self._tracks.items():
            gap = self._frame - tr.last_frame
            if sid in used or tr.class_name != det.class_name or not 0 < gap <= self.max_gap:
                continue
            ox, oy = (tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2
            h_old = max(tr.box[3] - tr.box[1], 1)
            dist = ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 / max(h_new, h_old)   # в высотах рамки
            near = dist <= 1.5 + 0.03 * gap        # чем дольше нет, тем дальше мог уйти
            if hist is not None and tr.hist is not None:
                sim = float(cv2.compareHist(hist, tr.hist, cv2.HISTCMP_CORREL))
                ok = sim >= self.sim_strict or (near and sim >= self.sim_thr)
            else:
                sim, ok = 0.0, near and gap <= 30   # объект слишком мал для сравнения цвета
            if ok and sim - 0.1 * dist > best_score:
                best_sid, best_score = sid, sim - 0.1 * dist
        return best_sid

    @staticmethod
    def _hist(frame, det: Detection):
        h, w = frame.shape[:2]
        bw, bh = det.x2 - det.x1, det.y2 - det.y1
        if bw < 12 or bh < 24:
            return None
        x1, x2 = max(det.x1 + int(0.15 * bw), 0), min(det.x2 - int(0.15 * bw), w)
        y1, y2 = max(det.y1 + int(0.10 * bh), 0), min(det.y1 + int(0.65 * bh), h)
        crop = frame[y1:y2, x1:x2]                 # верхняя часть тела: одежда, без земли и ног
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        return cv2.normalize(hist, hist, 1.0, 0, cv2.NORM_L1).astype(np.float32)

    def _forget_old(self) -> None:
        alive = {sid for sid, tr in self._tracks.items() if self._frame - tr.last_frame <= self.max_gap}
        self._tracks = {sid: tr for sid, tr in self._tracks.items() if sid in alive}
        self._alias = {raw: sid for raw, sid in self._alias.items() if sid in alive}