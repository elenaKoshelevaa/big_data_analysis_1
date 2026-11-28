import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.analytics.zone_monitor import ZoneMonitor
from src.capture.video_capture import VideoSource
from src.events.event_engine import EventEngine
from src.logging.setup import setup_logging
from src.monitoring.fps_meter import FPSMeter
from src.tracking.tracker import Tracker
from src.utils.config import load_config
from src.zones.geometry import bottom_center

import logging

logger = logging.getLogger("src.main")
WINDOW = "Industrial Vision"


def shrink(frame, max_width: int):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)))


def draw(frame, zone, rows):
    pts = np.array(zone, np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], (0, 255, 255))
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.polylines(frame, [pts], True, (0, 255, 255), 3)
    for det, inside in rows:
        color = (0, 0, 255) if inside else (0, 200, 0)          # красный: в зоне, зелёный: вне зоны
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        cv2.circle(frame, bottom_center(det), 9, (255, 255, 255), -1)   # точка, по которой проверяется зона
        cv2.circle(frame, bottom_center(det), 6, color, -1)
        state = "IN ZONE" if inside else "outside"
        label = f"#{det.track_id} {det.class_name} {det.confidence:.2f} {state}"
        cv2.putText(frame, label, (det.x1, max(det.y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

def put_text(frame, text, y, color, scale=1.0):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, 2)


def main():
    setup_logging()
    cfg = load_config()
    cam, mdl, evc = cfg["camera"], cfg["models"], cfg["events"]
    people_vehicles = mdl["active_models"]["people_vehicles"]
    # people_vehicles = mdl["active_models"]["ppe"]
    polygon = cfg["zones"]["restricted_zone_1"]["polygon"]

    source = VideoSource(cam["source"], cam["reconnect_sec"])
    tracker = Tracker(people_vehicles["path"], people_vehicles["conf"],
                      people_vehicles.get("classes"))
    monitor = ZoneMonitor(polygon, mdl["person_confidence"], mdl["vehicle_confidence"],
                          evc["temporal_n"], evc["temporal_m"])
    engine = EventEngine(cam["id"], cfg["storage"]["root"], evc["cooldown_sec"])
    fps_meter = FPSMeter()
    banner, banner_until = "", 0.0

    logger.info("Started. source=%s", cam["source"])
    try:
        source.open()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 540)

        while True:
            frame = shrink(source.read(), cam.get("max_width", 800))
            h, w = frame.shape[:2]

            detections = tracker.track(frame)                         # детекция + Track ID
            zone, rows, triggers = monitor.update(detections, w, h)   # ROI + подтверждение N из M
            draw(frame, zone, rows)                                   # рисуем до snapshot

            for trig in triggers:                                     # Event Engine
                det = trig.detection
                cx, cy = bottom_center(det)
                event = engine.emit(trig.event_type, det.confidence, det.track_id,
                                    {"x": round(cx / w, 3), "y": round(cy / h, 3)}, frame)
                if event:
                    banner, banner_until = f"{trig.event_type} #{det.track_id}", time.time() + 3

            put_text(frame, f"FPS: {fps_meter.tick():.1f}", 40, (0, 255, 0))
            if time.time() < banner_until:
                put_text(frame, "EVENT: " + banner, 80, (0, 0, 255), 0.8)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except Exception:
        logger.exception("Fatal error")
        raise
    finally:
        source.close()
        cv2.destroyAllWindows()
        logger.info("Stopped")


if __name__ == "__main__":
    main()
