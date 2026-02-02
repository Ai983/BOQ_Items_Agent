from __future__ import annotations

import math
from typing import Iterable, List, Tuple

import numpy as np

from .models import Point, Room, TextAnnotation
from .utils import ensure_dependency, optional_import


def shoelace_area(points: Iterable[Point]) -> float:
    pts = list(points)
    if len(pts) < 3:
        return 0.0
    area = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def polygon_perimeter(points: Iterable[Point]) -> float:
    pts = list(points)
    if len(pts) < 2:
        return 0.0
    return sum(math.dist(p1, p2) for p1, p2 in zip(pts, pts[1:] + pts[:1]))


def point_in_polygon(point: Point, polygon: Iterable[Point]) -> bool:
    x, y = point
    poly = list(polygon)
    inside = False
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1):
            inside = not inside
    return inside


def build_wall_mask(image) -> np.ndarray:
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        19,
        5,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thick = cv2.dilate(binary, kernel, iterations=1)
    closed = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def extract_rooms(
    image,
    wall_mask: np.ndarray,
    text_annotations: List[TextAnnotation],
    px_per_ft: float,
    min_area_sqft: float,
) -> List[Room]:
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    free_space = cv2.bitwise_not(wall_mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(free_space, connectivity=8)
    rooms: List[Room] = []
    for label in range(1, num_labels):
        area_px = stats[label, cv2.CC_STAT_AREA]
        if area_px < 1000:
            continue
        mask = (labels == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.01 * peri, True)
        polygon = [(float(pt[0][0]), float(pt[0][1])) for pt in approx]
        area_sqft = (shoelace_area(polygon) / (px_per_ft**2)) if px_per_ft > 0 else 0.0
        if area_sqft < min_area_sqft:
            continue
        perimeter_ft = (polygon_perimeter(polygon) / px_per_ft) if px_per_ft > 0 else 0.0
        name = _assign_room_name(polygon, text_annotations)
        audit = (
            "Room extracted from free-space flood fill on wall mask, polygon simplified via Douglas-Peucker."
            f" area_sqft={area_sqft:.2f}, perimeter_ft={perimeter_ft:.2f}"
        )
        rooms.append(
            Room(
                name=name,
                polygon=polygon,
                area_sqft=area_sqft,
                perimeter_ft=perimeter_ft,
                audit=audit,
                label_source="ocr" if name != "" else "auto",
            )
        )
    return rooms


def _assign_room_name(polygon: List[Point], text_annotations: List[TextAnnotation]) -> str:
    for annotation in text_annotations:
        if point_in_polygon(annotation.center, polygon):
            return annotation.text
    return ""


def simplify_polygon(points: List[Point], epsilon: float) -> List[Point]:
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    contour = np.array([[p] for p in points], dtype=np.float32)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    return [(float(pt[0][0]), float(pt[0][1])) for pt in approx]


def skeletonize_mask(mask: np.ndarray) -> np.ndarray:
    skimage_morph = optional_import("skimage.morphology")
    if skimage_morph is not None:
        skeleton = skimage_morph.skeletonize(mask > 0)
        return skeleton.astype(np.uint8)

    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")
    img = (mask > 0).astype(np.uint8) * 255
    size = np.size(img)
    skeleton = np.zeros(img.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    done = False
    while not done:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skeleton = cv2.bitwise_or(skeleton, temp)
        img = eroded.copy()
        zeros = size - cv2.countNonZero(img)
        if zeros == size:
            done = True
    return (skeleton > 0).astype(np.uint8)


def skeleton_length_px(skeleton: np.ndarray) -> float:
    return float(np.count_nonzero(skeleton))
