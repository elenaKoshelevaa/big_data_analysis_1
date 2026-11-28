import logging

from ultralytics import YOLO

from src.inference.types import Detection

logger = logging.getLogger(__name__)


class SegDetector:

    def __init__(self, model_path: str, confidence: float = 0.4):
        self.confidence = confidence
        try:
            self.model = YOLO(model_path)
            logger.info("Segmentation model loaded: %s", model_path)
        except Exception as e:
            logger.error("Cannot load segmentation model %s: %s", model_path, e)
            raise

    def predict(self, frame) -> list[Detection]:
        result = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
        polygons = result.masks.xy if getattr(result, "masks", None) is not None else None
        out: list[Detection] = []
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            mask = None
            if polygons is not None and i < len(polygons) and len(polygons[i]) >= 3:
                mask = [(int(x), int(y)) for x, y in polygons[i]]
            out.append(Detection(cls_id, str(result.names[cls_id]), float(box.conf.item()),
                                 x1, y1, x2, y2, None, mask))
        return out