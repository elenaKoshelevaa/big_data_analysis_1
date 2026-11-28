from __future__ import annotations

import sys
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

BG, CARD, LINE = (38, 32, 30), (56, 48, 45), (78, 70, 66)
TEXT, MUTED = (240, 236, 232), (165, 158, 152)
GREEN, RED, ORANGE = (110, 200, 90), (85, 85, 240), (50, 165, 250)
BLUE, YELLOW, GRAY = (240, 170, 70), (60, 225, 250), (120, 116, 114)
SMOKE = (215, 150, 190)                 # фиолетово-серый для рамки дыма
SPILL = (190, 170, 40)                  # бирюзовый для пятна разлива
FONT = cv2.FONT_HERSHEY_SIMPLEX

EVENT_STYLE = {
    "person_detected": ("Person detected", BLUE),
    "person_in_restricted_zone": ("Person in zone", RED),
    "vehicle_in_restricted_zone": ("Vehicle in zone", RED),
    "ppe_helmet_missing": ("No helmet", ORANGE),
    "ppe_vest_missing": ("No vest", ORANGE),
    "smoke_detected": ("Smoke", RED),
    "fire_detected": ("Fire", RED),
    "spill_detected": ("Spill", ORANGE),
    "camera_stream_lost": ("Camera lost", RED),
    "camera_stream_restored": ("Camera restored", GREEN),
}


def enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def screen_size() -> tuple[int, int]:
    try:
        import ctypes
        return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    except Exception:
        return 1366, 768


def fit_height(requested: int, frame_w: int, frame_h: int, panel_w: int) -> int:
    sw, sh = screen_size()
    by_height = int(sh * 0.88)
    by_width = int((sw * 0.96 - panel_w) * frame_h / frame_w)
    return max(420, min(requested, by_height, by_width))


def _text(img, s, x, y, scale=0.5, color=TEXT, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def _rounded(img, x1, y1, x2, y2, color, r=8):
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def _badge_state(present: bool, violation: bool, checked: bool):
    if not checked:
        return GRAY
    if violation:
        return RED
    return GREEN if present else ORANGE


def draw_scene(frame, zone, rows, ppe_status, ppe_dets, helmet_classes, vest_classes):
    pts = np.array(zone, np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], YELLOW)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    cv2.polylines(frame, [pts], True, YELLOW, 2, cv2.LINE_AA)

    for d in ppe_dets:                                          # каски и жилеты (тонкие рамки)
        name = d.class_name.lower()
        if name in helmet_classes or name in vest_classes:
            color = BLUE if name in helmet_classes else ORANGE
            cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), color, 1, cv2.LINE_AA)

    for det, inside in rows:                                    # люди и транспорт
        color = RED if inside else GREEN
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2, cv2.LINE_AA)
        label = f"#{det.track_id} {det.class_name}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        y = max(det.y1, th + 8)
        cv2.rectangle(frame, (det.x1, y - th - 8), (det.x1 + tw + 8, y), color, -1)
        _text(frame, label, det.x1 + 4, y - 4, 0.5, (255, 255, 255))
        px, py = (det.x1 + det.x2) // 2, det.y2                 # точка, по которой проверяется зона
        cv2.circle(frame, (px, py), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 5, color, -1, cv2.LINE_AA)

        st = ppe_status.get(det.track_id) if det.class_name == "person" else None
        if st is not None:                                      # индикаторы H и V
            for k, (letter, present, viol) in enumerate((("H", st.helmet, st.helmet_violation),
                                                         ("V", st.vest, st.vest_violation))):
                x, by = det.x1 + k * 22, min(det.y2 + 4, frame.shape[0] - 24)
                cv2.rectangle(frame, (x, by), (x + 18, by + 18),
                              _badge_state(present, viol, st.checked), -1)
                _text(frame, letter, x + 4, by + 14, 0.45, (255, 255, 255), 1)


def draw_hazards(frame, shown):
    """Рамки дыма и огня. Принятые детекции яркие, отфильтрованные серые с причиной:
    так видно, как подавляются ложные срабатывания (фары, пар, мелкие вспышки)."""
    for d, kind, verdict in shown:
        if verdict == "ok":
            color, thick, label = (RED if kind == "fire" else SMOKE), 3, f"{kind.upper()} {d.confidence:.2f}"
        else:
            color, thick, label = GRAY, 1, f"{kind} ({verdict})"
        cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), color, thick, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        y = d.y2 + th + 8 if d.y1 < th + 10 else d.y1
        cv2.rectangle(frame, (d.x1, y - th - 8), (d.x1 + tw + 8, y), color, -1)
        _text(frame, label, d.x1 + 4, y - 4, 0.5, (255, 255, 255))

def draw_spills(frame, shown):
    """Пятно разлива: заливка по контуру маски (или рамка, если модель без сегментации).
    Отфильтрованные детекции серые с причиной."""
    overlay = frame.copy()
    for d, _, verdict in shown:
        if verdict == "ok" and d.mask:
            cv2.fillPoly(overlay, [np.array(d.mask, np.int32)], SPILL)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    for d, _, verdict in shown:
        ok = verdict == "ok"
        color, label = (SPILL, f"SPILL {d.confidence:.2f}") if ok else (GRAY, f"spill ({verdict})")
        if d.mask:
            cv2.polylines(frame, [np.array(d.mask, np.int32)], True, color, 3 if ok else 1, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), color, 3 if ok else 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        y = d.y2 + th + 8 if d.y1 < th + 10 else d.y1
        cv2.rectangle(frame, (d.x1, y - th - 8), (d.x1 + tw + 8, y), color, -1)
        _text(frame, label, d.x1 + 4, y - 4, 0.5, (255, 255, 255))


class Dashboard:
    def __init__(self, camera_id: str, height: int = 600, panel_width: int = 360):
        self.camera_id = camera_id
        self.height = height
        self.pw = panel_width
        self.events = deque(maxlen=10)
        self.total = 0
        self._flash_until = 0.0
        self._flash_color = RED

    def add_event(self, event) -> None:
        label, color = EVENT_STYLE.get(event.event_type, (event.event_type.replace("_", " "), GRAY))
        try:
            ts = datetime.fromisoformat(event.timestamp).astimezone().strftime("%H:%M:%S")
        except ValueError:
            ts = ""
        self.events.appendleft((ts, label, event.track_id, color))
        self.total += 1
        self._flash_until, self._flash_color = time.time() + 1.5, color

    def render(self, frame, stats: dict, ppe_status: dict, paused: bool = False,
               hazards: dict | None = None, camera_lost_sec: float | None = None):
        """camera_lost_sec: None, если камера работает, иначе сколько секунд нет сигнала."""
        h = self.height
        hazards = hazards or {}
        w = int(frame.shape[1] * h / frame.shape[0])
        video = cv2.resize(frame, (w, h), interpolation=cv2.INTER_CUBIC)
        if camera_lost_sec is not None:  # нет сигнала камеры
            video = (video * 0.3).astype(np.uint8)
            _text(video, "NO SIGNAL", w // 2 - 150, h // 2 - 10, 1.6, RED, 3)
            _text(video, f"reconnecting... {camera_lost_sec:.0f} s", w // 2 - 130, h // 2 + 34, 0.8, TEXT, 1)
        elif any(st.confirmed for st in hazards.values()) and int(time.time() * 2) % 2 == 0:
            cv2.rectangle(video, (0, 0), (w - 1, h - 1), RED, 10)  # мигающая рамка: опасность
        elif time.time() < self._flash_until:  # цветная рамка при новом событии
            cv2.rectangle(video, (0, 0), (w - 1, h - 1), self._flash_color, 6)
        panel = self._panel(stats, ppe_status, paused, hazards, camera_lost_sec is not None)
        return np.hstack([video, panel])

    def _panel(self, stats, ppe_status, paused, hazards, camera_lost=False):
        pw, h = self.pw, self.height
        p = np.full((h, pw, 3), BG, np.uint8)

        _text(p, "INDUSTRIAL VISION", 18, 34, 0.8, TEXT, 2)
        _text(p, f"CAMERA {self.camera_id}", 18, 57, 0.52, MUTED)
        if camera_lost:
            dot, label = RED, "NO SIGNAL"
        else:
            dot, label = (YELLOW, "PAUSED") if paused else (GREEN, "LIVE")
        cv2.circle(p, (pw - 118, 51), 6, dot, -1, cv2.LINE_AA)
        _text(p, label, pw - 106, 57, 0.6, dot, 2)
        cv2.line(p, (14, 70), (pw - 14, 70), LINE, 1)

        fps = stats.get("fps", 0.0)
        cards = [("FPS", f"{fps:.1f}", GREEN if fps >= 10 else ORANGE),  # цель методички: от 10 FPS
                 ("PEOPLE", str(stats.get("people", 0)), TEXT),
                 ("VEHICLES", str(stats.get("vehicles", 0)), TEXT),
                 ("IN ZONE", str(stats.get("in_zone", 0)), RED if stats.get("in_zone", 0) else TEXT),
                 ("PPE VIOLATIONS", str(stats.get("violations", 0)), RED if stats.get("violations", 0) else TEXT),
                 ("EVENTS", str(self.total), TEXT)]
        cw, ch, gap, y0 = (pw - 42) // 2, 50, 8, 80
        for i, (name, value, color) in enumerate(cards):
            x, y = 14 + (i % 2) * (cw + 14), y0 + (i // 2) * (ch + gap)
            _rounded(p, x, y, x + cw, y + ch, CARD)
            _text(p, name, x + 12, y + 18, 0.46, MUTED)
            _text(p, value, x + 12, y + 43, 0.9, color, 2)
        y = y0 + 3 * (ch + gap) + 4

        bw = (pw - 28 - 16) // 3  # дым, огонь, разлив
        for k, (kind, title) in enumerate((("smoke", "SMOKE"), ("fire", "FIRE"), ("spill", "SPILL"))):
            st = hazards.get(kind)
            if st is not None and st.confirmed:
                color, text = RED, f"{title} !!"
            elif st is not None and st.present:
                color, text = ORANGE, f"{title} ?"
            else:
                color, text = GREEN, f"{title} ok"
            x = 14 + k * (bw + 8)
            _rounded(p, x, y, x + bw, y + 30, color, 7)
            _text(p, text, x + 10, y + 21, 0.5, (255, 255, 255), 1)
        y += 42

        _text(p, "PPE CHECK", 18, y + 14, 0.55, MUTED, 1)
        cv2.line(p, (118, y + 9), (pw - 14, y + 9), LINE, 1)
        y += 28
        rows = sorted(ppe_status.items(),
                      key=lambda kv: (not (kv[1].helmet_violation or kv[1].vest_violation), kv[0]))
        max_rows = 4 if h >= 700 else (3 if h >= 600 else 2)
        if not rows:
            _text(p, "no people in view", 18, y + 16, 0.55, MUTED)
            y += 32
        for tid, st in rows[:max_rows]:
            _text(p, f"#{tid}", 18, y + 19, 0.62, TEXT, 1)
            for k, (name, present, viol) in enumerate((("HELMET", st.helmet, st.helmet_violation),
                                                       ("VEST", st.vest, st.vest_violation))):
                x = 76 + k * 140
                color = _badge_state(present, viol, st.checked)
                text = name if not st.checked else (f"NO {name}" if viol else (name if present else f"{name} ?"))
                _rounded(p, x, y, x + 132, y + 28, color, 7)
                _text(p, text, x + 12, y + 20, 0.55, (255, 255, 255), 1)
            y += 34
        if len(rows) > max_rows:
            _text(p, f"+{len(rows) - max_rows} more", 18, y + 12, 0.5, MUTED)
            y += 20

        y += 6
        _text(p, "EVENTS", 18, y + 14, 0.55, MUTED, 1)
        cv2.line(p, (92, y + 9), (pw - 14, y + 9), LINE, 1)
        y += 28
        room = max(1, (h - y - 30) // 44)
        if not self.events:
            _text(p, "no events yet", 18, y + 16, 0.55, MUTED)
        for ts, label, tid, color in list(self.events)[:room]:
            cv2.rectangle(p, (14, y), (18, y + 34), color, -1)
            _text(p, label, 28, y + 15, 0.62, TEXT, 1)
            _text(p, ts, 28, y + 32, 0.46, MUTED)
            if tid is not None:
                _text(p, f"#{tid}", pw - 64, y + 15, 0.62, color, 2)
            y += 44

        _text(p, "Q quit  SPACE pause  S shot  X cut camera", 18, h - 12, 0.44, MUTED)
        return p