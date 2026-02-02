from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from .models import Room, ScaleResult, WallSegment
from .utils import ensure_dependency, optional_import


def draw_rooms_overlay(image, rooms: List[Room], output_path: Path) -> Path:
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    overlay = image.copy()
    for room in rooms:
        polygon = np.array(room.polygon, dtype=np.int32)
        if polygon.shape[0] < 3:
            continue
        cv2.polylines(overlay, [polygon], True, (0, 255, 0), 2)
        if room.name:
            center = polygon.mean(axis=0).astype(int)
            cv2.putText(
                overlay,
                room.name,
                (int(center[0]), int(center[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )
    cv2.imwrite(str(output_path), overlay)
    return output_path


def draw_walls_overlay(image, walls: List[WallSegment], output_path: Path) -> Path:
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    overlay = image.copy()
    for wall in walls:
        cv2.line(
            overlay,
            (int(wall.start[0]), int(wall.start[1])),
            (int(wall.end[0]), int(wall.end[1])),
            (0, 0, 255),
            2,
        )
    cv2.imwrite(str(output_path), overlay)
    return output_path


def draw_scale_overlay(image, scale: ScaleResult, output_path: Path) -> Path:
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    overlay = image.copy()
    text = f"Scale px/ft: {scale.px_per_ft:.2f} (conf {scale.confidence:.2f})"
    cv2.putText(
        overlay,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        3,
    )
    cv2.putText(
        overlay,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        1,
    )
    cv2.imwrite(str(output_path), overlay)
    return output_path


def collect_debug_paths(page_id: str, output_dir: Path) -> Dict[str, str]:
    debug_dir = output_dir / "debug" / page_id
    debug_dir.mkdir(parents=True, exist_ok=True)
    return {
        "rooms_overlay": str(debug_dir / "rooms_overlay.png"),
        "walls_overlay": str(debug_dir / "walls_overlay.png"),
        "scale_overlay": str(debug_dir / "scale_overlay.png"),
    }
