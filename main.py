import logging
import os
import time
from pathlib import Path

import cv2

os.chdir(Path(__file__).resolve().parent)

from src.analytics.ppe_monitor import PersonPpe, PpeMonitor
from src.analytics.zone_monitor import VEHICLES, ZoneMonitor
from src.capture.video_capture import VideoSource
from src.events.event_engine import EventEngine
from src.inference.detector import Detector
from src.logging.setup import setup_logging
from src.monitoring.fps_meter import FPSMeter
from src.tracking.id_stabilizer import IdStabilizer
from src.tracking.tracker import Tracker
from src.ui.dashboard import Dashboard, draw_scene, enable_dpi_awareness, fit_height
from src.utils.config import load_config
from src.zones.geometry import bottom_center

logger = logging.getLogger("src.main")
WINDOW = "Industrial Vision"


def shrink(frame, max_width: int):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)))


def main():
    enable_dpi_awareness()
    setup_logging()
    cfg = load_config()
    cam, mdl, evc = cfg["camera"], cfg["models"], cfg["events"]
    trk, ppe_cfg, ui = cfg.get("tracking", {}), cfg["ppe"], cfg.get("ui", {})
    stab_cfg = trk.get("stabilizer", {})
    pv, ppe_model = mdl["active_models"]["people_vehicles"], mdl["active_models"]["ppe"]
    polygon = cfg["zones"]["restricted_zone_1"]["polygon"]

    source = VideoSource(cam["source"], cam["reconnect_sec"])
    tracker = Tracker(pv["path"], pv["conf"], pv.get("classes"),
                      trk.get("tracker_config", "bytetrack.yaml"))
    stabilizer = None
    if stab_cfg.get("enabled", True):
        stabilizer = IdStabilizer(stab_cfg.get("max_gap_frames", 150),
                                  stab_cfg.get("similarity_threshold", 0.6),
                                  stab_cfg.get("strict_similarity", 0.85))
    ppe_detector = Detector(ppe_model["path"], ppe_model["conf"])
    ppe_monitor = PpeMonitor(ppe_cfg["helmet_classes"], ppe_cfg["vest_classes"],
                             ppe_cfg["min_person_height"], ppe_cfg["temporal_n"], ppe_cfg["temporal_m"])
    zone_monitor = ZoneMonitor(polygon, mdl["person_confidence"], mdl["vehicle_confidence"],
                               evc["temporal_n"], evc["temporal_m"])
    engine = EventEngine(cam["id"], cfg["storage"]["root"], evc["cooldown_sec"])
    dashboard = Dashboard(cam["id"], ui.get("height", 600), ui.get("panel_width", 360))
    fps_meter = FPSMeter()

    helmet_classes = {c.lower() for c in ppe_cfg["helmet_classes"]}
    vest_classes = {c.lower() for c in ppe_cfg["vest_classes"]}
    infer_every = max(1, ppe_cfg.get("infer_every", 2))
    max_width = cam.get("max_width", 800)

    ppe_dets, ppe_status = [], {}
    frame_idx, paused, last = 0, False, None
    view, fitted = None, False

    logger.info("Started. source=%s", cam["source"])
    try:
        source.open()
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

        while True:
            if not paused:
                frame = shrink(source.read(), max_width)
                h, w = frame.shape[:2]
                if not fitted:
                    dashboard.height = fit_height(ui.get("height", 600), w, h, dashboard.pw)
                    fitted = True

                # детекция + tracking, затем восстановление ID после перекрытий
                detections = tracker.track(frame)
                if stabilizer:
                    detections = stabilizer.update(detections, frame)

                # зона ROI
                zone, rows, triggers = zone_monitor.update(detections, w, h)

                # СИЗ: каски/жилеты ищем не на каждом кадре (экономим FPS)
                persons = [d for d in detections if d.class_name == "person" and d.track_id is not None
                           and d.confidence >= mdl["person_confidence"]]
                if frame_idx % infer_every == 0:
                    ppe_dets = ppe_detector.predict(frame)
                    ppe_status, ppe_triggers = ppe_monitor.update(persons, ppe_dets)
                    triggers += ppe_triggers
                ids_now = {p.track_id for p in persons}
                ppe_status = {tid: st for tid, st in ppe_status.items() if tid in ids_now}
                for tid in ids_now:
                    ppe_status.setdefault(tid, PersonPpe())

                # рисуем (до сохранения snapshot, чтобы он был с рамками)
                draw_scene(frame, zone, rows, ppe_status, ppe_dets, helmet_classes, vest_classes)

                # Event Engine
                for trig in triggers:
                    det = trig.detection
                    cx, cy = bottom_center(det)
                    event = engine.emit(trig.event_type, det.confidence, det.track_id,
                                        {"x": round(cx / w, 3), "y": round(cy / h, 3)}, frame)
                    if event:
                        dashboard.add_event(event)

                stats = {"fps": fps_meter.tick(),
                         "people": len(persons),
                         "vehicles": sum(1 for d, _ in rows if d.class_name in VEHICLES),
                         "in_zone": sum(1 for _, inside in rows if inside),
                         "violations": sum(1 for s in ppe_status.values()
                                           if s.helmet_violation or s.vest_violation)}
                last = (frame, stats)
                frame_idx += 1

            if last is not None:
                view = dashboard.render(last[0], last[1], ppe_status, paused)
                cv2.imshow(WINDOW, view)

            key = cv2.waitKey(30 if paused else 1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("s") and view is not None:
                os.makedirs("screenshots", exist_ok=True)
                path = f"screenshots/shot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(path, view)
                logger.info("Screenshot saved: %s", path)
    except Exception:
        logger.exception("Fatal error")
        raise
    finally:
        source.close()
        cv2.destroyAllWindows()
        logger.info("Stopped")


if __name__ == "__main__":
    main()