from ultralytics import YOLO
from src.inference.types import Detection
import logging

logger = logging.getLogger(__name__)


class MultiDetector:
    def __init__(self, model_configs: dict):
        """
        model_configs - словарь, где ключ - имя задачи,
        а значение - путь к модели и порог уверенности.
        Пример: {'ppe': {'path': 'models/ppe_best.pt', 'conf': 0.6}}
        """
        self.models = {}
        for name, cfg in model_configs.items():
            try:
                logger.info(f"Загрузка модели '{name}' из {cfg['path']}...")
                self.models[name] = {
                    'model': YOLO(cfg['path']),
                    'conf': cfg['conf']
                }
            except Exception as e:
                logger.error(f"Не удалось загрузить модель {name}: {e}")

    def predict(self, frame) -> list[Detection]:
        all_detections = []

        for name, model_data in self.models.items():
            model = model_data['model']
            conf = model_data['conf']

            # Запускаем модель
            results = model.predict(frame, conf=conf, verbose=False)[0]
            names = results.names

            for box in results.boxes:
                cls_id = int(box.cls.item())
                conf_val = float(box.conf.item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                all_detections.append(Detection(
                    class_id=cls_id,
                    class_name=str(names[cls_id]),
                    confidence=conf_val,
                    x1=x1, y1=y1, x2=x2, y2=y2
                ))

        return all_detections