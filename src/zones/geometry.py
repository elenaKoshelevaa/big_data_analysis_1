import cv2
import numpy as np


def bottom_center(det) -> tuple[int, int]:
    """Нижняя центральная точка bbox: примерно точка контакта объекта с землёй."""
    return ((det.x1 + det.x2) // 2, det.y2)


def to_pixels(polygon_norm, width: int, height: int) -> list[tuple[int, int]]:
    """Нормированные координаты [0;1] -> пиксели текущего кадра."""
    return [(int(x * width), int(y * height)) for x, y in polygon_norm]


def point_in_polygon(point: tuple[int, int], polygon_px: list[tuple[int, int]]) -> bool:
    contour = np.array(polygon_px, dtype=np.int32)
    pt = (float(point[0]), float(point[1]))
    return cv2.pointPolygonTest(contour, pt, False) >= 0
