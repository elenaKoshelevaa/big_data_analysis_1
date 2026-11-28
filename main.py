import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.chdir(Path(__file__).resolve().parent)

from src.analytics.fire_monitor import HazardMonitor
from src.analytics.ppe_monitor import PersonPpe, PpeMonitor
from src.analytics.spill_monitor import SpillMonitor
from src.analytics.zone_monitor import VEHICLES, ZoneMonitor
from src.capture.video_capture import VideoSource
from src.events.event_engine import EventEngine
from src.events.retention import cleanup_old_events
from src.inference.detector import Detector
from src.inference.seg_detector import SegDetector
from src.logging.setup import setup_logging
from src.monitoring.fps_meter import FPSMeter
from src.monitoring.system_monitor import SystemMonitor
from src.tracking.id_stabilizer import IdStabilizer
from src.tracking.tracker import Tracker
from src.ui.dashboard import (Dashboard, draw_hazards, draw_scene, draw_spills,
                              enable_dpi_awareness, fit_height)
from src.utils.config import load_config
from src.zones.geometry import bottom_center

logger = logging.getLogger("src.main")
cam_log = logging.getLogger("src.capture.status")      # попадает и в camera_errors.log
WINDOW = "Industrial Vision"
HAZARD_EVENTS = ("smoke_detected", "fire_detected", "spill_detected")


def shrink(frame, max_width: int):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)))


def main():
    enable_dpi_awareness()
    setup_logging()
    cfg = load_config()
    cam, mdl, evc, store = cfg["camera"], cfg["models"], cfg["events"], cfg["storage"]
    trk, ppe_cfg, hz_cfg = cfg.get("tracking", {}), cfg["ppe"], cfg["hazard"]
    spill_cfg, mon_cfg, ui = cfg.get("spill", {}), cfg.get("monitoring", {}), cfg.get("ui", {})
    stab_cfg = trk.get("stabilizer", {})
    models = mdl["active_models"]
    polygon = cfg["zones"]["restricted_zone_1"]["polygon"]

    cleanup_old_events(store["root"], store.get("retention_days", 30))

    source = VideoSource(cam["source"], cam["reconnect_sec"])
    tracker = Tracker(models["people_vehicles"]["path"], models["people_vehicles"]["conf"],
                      models["people_vehicles"].get("classes"), trk.get("tracker_config", "bytetrack.yaml"))
    stabilizer = None
    if stab_cfg.get("enabled", True):
        stabilizer = IdStabilizer(stab_cfg.get("max_gap_frames", 150),
                                  stab_cfg.get("similarity_threshold", 0.6),
                                  stab_cfg.get("strict_similarity", 0.85))
    ppe_detector = Detector(models["ppe"]["path"], models["ppe"]["conf"])
    ppe_monitor = PpeMonitor(ppe_cfg["helmet_classes"], ppe_cfg["vest_classes"],
                             ppe_cfg["min_person_height"], ppe_cfg["temporal_n"], ppe_cfg["temporal_m"])
    fire_detector = Detector(models["fire_smoke"]["path"], models["fire_smoke"]["conf"])
    hazard_monitor = HazardMonitor.from_config(hz_cfg)

    spill_detector = spill_monitor = None                 # разлив: исследовательская функция, модель необязательна
    if spill_cfg.get("enabled", False):
        spill_path = models.get("spill", {}).get("path", "")
        if os.path.exists(spill_path):
            spill_detector = SegDetector(spill_path, models["spill"].get("conf", 0.4))
            spill_monitor = SpillMonitor.from_config(spill_cfg)
        else:
            logger.warning("Spill detection disabled: model not found (%s)", spill_path)

    zone_monitor = ZoneMonitor(polygon, mdl["person_confidence"], mdl["vehicle_confidence"],
                               evc["temporal_n"], evc["temporal_m"])
    engine = EventEngine(cam["id"], store["root"], evc["cooldown_sec"])
    dashboard = Dashboard(cam["id"], ui.get("height", 600), ui.get("panel_width", 360))
    sysmon = SystemMonitor(mon_cfg.get("status_file", "status.json"), mon_cfg.get("interval_sec", 10))
    fps_meter = FPSMeter()

    helmet_classes = {c.lower() for c in ppe_cfg["helmet_classes"]}
    vest_classes = {c.lower() for c in ppe_cfg["vest_classes"]}
    ppe_every = max(1, ppe_cfg.get("infer_every", 2))
    hz_every = max(1, hz_cfg.get("infer_every", 4))
    spill_every = max(1, spill_cfg.get("infer_every", 6))
    max_width = cam.get("max_width", 800)

    def emit(event_type, confidence, track_id, coords, evidence):
        """Event Engine с защитой: ошибка записи (диск полон и т.п.) пишется в журнал, программа живёт."""
        try:
            event = engine.emit(event_type, confidence, track_id, coords, evidence)
        except OSError:
            logger.exception("Cannot save event %s", event_type)
            return
        if event:
            dashboard.add_event(event)

    ppe_dets, ppe_status = [], {}
    hazard_states, hazard_shown, spill_shown = {}, [], []
    blank = np.zeros((360, 640, 3), np.uint8)
    last = (blank, {"fps": 0.0})
    frame_idx, paused, cut, fitted = 0, False, False, False
    lost_since = None                                      # когда пропал сигнал камеры
    view = None

    logger.info("Started. source=%s", cam["source"])
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

        while True:
            if not paused:
                # получение кадра; сбой это событие camera_stream_lost, а не падение программы
                frame = None
                try:
                    if cut:
                        raise RuntimeError("simulated camera cut")
                    frame = shrink(source.read(), max_width)
                except RuntimeError as e:
                    if lost_since is None:                 # Detection -> Logging -> Recovery -> Notification
                        lost_since = time.time()
                        cam_log.error("Camera stream lost: %s", e)
                        emit("camera_stream_lost", 1.0, None, {}, last[0].copy())
                    time.sleep(0.2 if cut else 0.5)        # повторная попытка на следующем проходе цикла

                if frame is not None:
                    if lost_since is not None:
                        cam_log.warning("Camera stream restored after %.1f s", time.time() - lost_since)
                        lost_since = None
                        emit("camera_stream_restored", 1.0, None, {}, frame)
                    h, w = frame.shape[:2]
                    if not fitted:                         # подбираем размер окна под экран
                        dashboard.height = fit_height(ui.get("height", 600), w, h, dashboard.pw)
                        fitted = True

                    # детекция + tracking, затем восстановление ID после перекрытий
                    detections = tracker.track(frame)
                    if stabilizer:
                        detections = stabilizer.update(detections, frame)

                    # зона ROI
                    zone, rows, triggers = zone_monitor.update(detections, w, h)

                    # СИЗ: каски/жилеты
                    persons = [d for d in detections if d.class_name == "person" and d.track_id is not None
                               and d.confidence >= mdl["person_confidence"]]
                    if frame_idx % ppe_every == 0:
                        ppe_dets = ppe_detector.predict(frame)
                        ppe_status, ppe_triggers = ppe_monitor.update(persons, ppe_dets)
                        triggers += ppe_triggers
                    ids_now = {p.track_id for p in persons}
                    ppe_status = {tid: st for tid, st in ppe_status.items() if tid in ids_now}
                    for tid in ids_now:
                        ppe_status.setdefault(tid, PersonPpe())

                    # дым и огонь; разлив
                    if frame_idx % hz_every == hz_every - 1:
                        states, hz_triggers, hazard_shown = hazard_monitor.update(
                            fire_detector.predict(frame), frame)
                        hazard_states.update(states)
                        triggers += hz_triggers
                    if spill_detector and frame_idx % spill_every == 1 % spill_every:
                        hazard_states["spill"], sp_triggers, spill_shown = spill_monitor.update(
                            spill_detector.predict(frame), w, h)
                        triggers += sp_triggers

                    # рисуем (до сохранения snapshot, чтобы он был с рамками)
                    draw_spills(frame, spill_shown)
                    draw_scene(frame, zone, rows, ppe_status, ppe_dets, helmet_classes, vest_classes)
                    draw_hazards(frame, hazard_shown)

                    # Event Engine
                    for trig in triggers:
                        det = trig.detection
                        if trig.event_type in HAZARD_EVENTS:       # у дыма, огня и разлива точка: центр рамки
                            cx, cy = (det.x1 + det.x2) // 2, (det.y1 + det.y2) // 2
                        else:
                            cx, cy = bottom_center(det)
                        emit(trig.event_type, det.confidence, det.track_id,
                             {"x": round(cx / w, 3), "y": round(cy / h, 3)}, frame)

                    stats = {"fps": fps_meter.tick(),
                             "people": len(persons),
                             "vehicles": sum(1 for d, _ in rows if d.class_name in VEHICLES),
                             "in_zone": sum(1 for _, inside in rows if inside),
                             "violations": sum(1 for s in ppe_status.values()
                                               if s.helmet_violation or s.vest_violation)}
                    last = (frame, stats)
                    frame_idx += 1

            # мониторинг системы (status.json для API и журнал system_monitoring.log)
            sysmon.update(last[1].get("fps", 0.0), "lost" if lost_since else "connected", dashboard.total)

            lost_sec = None if lost_since is None else time.time() - lost_since
            view = dashboard.render(last[0], last[1], ppe_status, paused, hazard_states, lost_sec)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(30 if paused else 1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("x"):
                cut = not cut
                logger.info("Simulated camera cut: %s", "ON" if cut else "OFF")
            if key == ord("s"):
                os.makedirs("screenshots", exist_ok=True)
                path = f"screenshots/shot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(path, view)
                logger.info("Screenshot saved: %s", path)
    except Exception:
        logger.critical("Fatal error", exc_info=True)
        raise
    finally:
        source.close()
        cv2.destroyAllWindows()
        logger.info("Stopped")


if __name__ == "__main__":
    main()