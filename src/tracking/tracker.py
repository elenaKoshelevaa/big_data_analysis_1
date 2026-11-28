import logging

from ultralytics import YOLO

from src.inference.types import Detection

logger = logging.getLogger(__name__)


class Tracker:
    def __init__(self, model_path: str, confidence: float = 0.5,
                 classes: list[int] | None = None, tracker_cfg: str = "bytetrack.yaml"):
        self.confidence = confidence
        self.classes = classes
        self.tracker_cfg = tracker_cfg
        try:
            self.model = YOLO(model_path)
            logger.info("Tracker model loaded: %s", model_path)
        except Exception as e:
            logger.error("Cannot load tracker model %s: %s", model_path, e)
            raise

    def track(self, frame) -> list[Detection]:
        result = self.model.track(
            frame, conf=self.confidence, classes=self.classes,
            persist=True, tracker=self.tracker_cfg, verbose=False,
        )[0]
        out: list[Detection] = []
        for box in result.boxes:
            cls_id = int(box.cls.item())
            track_id = int(box.id.item()) if box.id is not None else None
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            out.append(Detection(
                class_id=cls_id,
                class_name=str(result.names[cls_id]),
                confidence=float(box.conf.item()),
                x1=x1, y1=y1, x2=x2, y2=y2,
                track_id=track_id,
            ))
        return out
