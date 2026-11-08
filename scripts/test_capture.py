import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from src.capture.video_capture import VideoSource
from src.monitoring.fps_meter import FPSMeter
from src.utils.config import load_config

# True  - видео идёт в темпе оригинала (для просмотра)
# False - без пауз, fps показывает максимальную скорость цикла
REALTIME = True


def main():
    config = load_config()

    video_path = config['camera']['source']
    reconnect_sec = config['camera']['reconnect_sec']

    source = VideoSource(source=video_path, reconnect_sec=reconnect_sec)
    fps_meter = FPSMeter()

    window_name = "Video Test"

    try:
        source.open()

        # Получаем родной FPS видео для синхронизации времени
        video_fps = source.cap.get(cv2.CAP_PROP_FPS) or 30
        frame_time = 1.0 / video_fps
        next_time = time.perf_counter()

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 450)

        print(f"Запущено видео: {video_path}")
        print(f"Родной FPS: {video_fps:.1f}")

        while True:
            frame = source.read()
            if frame is None:
                continue

            fps = fps_meter.tick()

            # Уменьшаем кадр, если он слишком большой
            height, width = frame.shape[:2]
            if width > 800:
                new_width = 800
                new_height = int(height * (new_width / width))
                frame = cv2.resize(frame, (new_width, new_height))

            text = f"FPS: {fps:.1f}"
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 0), 3)
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            # Выдерживаем темп оригинала
            if REALTIME:
                next_time += frame_time
                delay = next_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_time = time.perf_counter()

            if key == ord('q'):
                break

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except Exception as e:
        print(f"Ошибка: {e}")
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()