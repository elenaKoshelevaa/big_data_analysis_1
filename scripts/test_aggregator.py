import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from src.capture.video_capture import VideoSource
from src.monitoring.fps_meter import FPSMeter
from src.inference.multi_detector import MultiDetector
from src.utils.config import load_config


def main():
    config = load_config()
    video_path = config['camera']['source']

    detector = MultiDetector(config['models']['active_models'])

    source = VideoSource(source=video_path, reconnect_sec=2.0)
    fps_meter = FPSMeter()
    window_name = "Multi-Model Aggregator"

    try:
        source.open()
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 450)

        while True:
            frame = source.read()
            if frame is None:
                continue

            fps = fps_meter.tick()

            # Уменьшаем кадр
            height, width = frame.shape[:2]
            if width > 800:
                new_width = 800
                new_height = int(height * (new_width / width))
                frame = cv2.resize(frame, (new_width, new_height))

            detections = detector.predict(frame)

            for det in detections:
                name_lower = det.class_name.lower()

                # Цветовая схема для разных классов
                if name_lower in ["person", "car", "truck", "bus"]:
                    color = (0, 255, 0)  # Зеленый
                elif "helmet" in name_lower:
                    color = (0, 255, 255)  # Желтый
                elif "vest" in name_lower:
                    color = (0, 165, 255)  # Оранжевый
                elif name_lower == "fire":
                    color = (0, 0, 255)  # Красный
                elif name_lower == "smoke":
                    color = (200, 200, 200)  # Серый
                else:
                    color = (255, 255, 255)  # Белый

                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
                label = f"{det.class_name} {det.confidence:.2f}"
                cv2.putText(frame, label, (det.x1, det.y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            text = f"FPS: {fps:.1f}"
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 0), 3)
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except Exception as e:
        print(f"Ошибка: {e}")
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()