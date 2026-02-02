from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

from .models import DetectedObject, QuantityItem, Room, WallSegment
from .plan_geometry import skeleton_length_px, skeletonize_mask


def compute_room_quantities(
    rooms: List[Room],
    wall_height_ft: float,
    floor_material: str,
    ceiling_material: str,
    wall_finish_material: str,
) -> List[QuantityItem]:
    items: List[QuantityItem] = []
    for room in rooms:
        items.append(
            QuantityItem(
                item_type="Flooring",
                material_type=floor_material,
                quantity=room.area_sqft,
                unit="sqft",
                audit=f"Room area from polygon. {room.audit}",
            )
        )
        items.append(
            QuantityItem(
                item_type="Ceiling",
                material_type=ceiling_material,
                quantity=room.area_sqft,
                unit="sqft",
                audit=f"Ceiling area assumed equal to room area. {room.audit}",
            )
        )
        wall_finish_area = room.perimeter_ft * wall_height_ft
        items.append(
            QuantityItem(
                item_type="Wall Finish",
                material_type=wall_finish_material,
                quantity=wall_finish_area,
                unit="sqft",
                audit=(
                    f"Wall finish computed as perimeter_ft * wall_height_ft ({room.perimeter_ft:.2f} * {wall_height_ft})."
                ),
            )
        )
    return items


def compute_wall_segments_from_masks(
    masks_by_label: Dict[str, List[np.ndarray]],
    px_per_ft: float,
) -> Tuple[List[WallSegment], Dict[str, float]]:
    wall_segments: List[WallSegment] = []
    lengths_ft: Dict[str, float] = {}
    for label, masks in masks_by_label.items():
        total_px = 0.0
        for mask in masks:
            skeleton = skeletonize_mask(mask)
            length_px = skeleton_length_px(skeleton)
            total_px += length_px
        length_ft = (total_px / px_per_ft) if px_per_ft > 0 else 0.0
        lengths_ft[label] = length_ft
        wall_segments.append(
            WallSegment(
                start=(0.0, 0.0),
                end=(length_ft, 0.0),
                kind=label,
                audit=f"Skeletonized segmentation masks for {label}: length_px={total_px:.2f}",
            )
        )
    return wall_segments, lengths_ft


def compute_partition_quantities(
    lengths_ft: Dict[str, float],
    partition_label: str,
    partition_height_ft: float,
    partition_sides: int,
    partition_material: str,
) -> List[QuantityItem]:
    items: List[QuantityItem] = []
    length_ft = lengths_ft.get(partition_label, 0.0)
    if length_ft <= 0:
        return items
    area = length_ft * partition_height_ft * partition_sides
    items.append(
        QuantityItem(
            item_type="Partition",
            material_type=partition_material,
            quantity=area,
            unit="sqft",
            audit=(
                f"Partition area computed from skeleton length {length_ft:.2f} ft * height {partition_height_ft} * sides {partition_sides}."
            ),
        )
    )
    return items


def compute_furniture_quantities(
    detections: List[DetectedObject],
    furniture_material: str,
    conf_thres: float,
) -> List[QuantityItem]:
    items: List[QuantityItem] = []
    counts = Counter(d.label for d in detections if d.confidence >= conf_thres)
    for label, count in counts.items():
        items.append(
            QuantityItem(
                item_type="Furniture",
                material_type=label or furniture_material,
                quantity=float(count),
                unit="count",
                audit=f"Counted {count} detections above conf_thres={conf_thres}.",
            )
        )
    return items
