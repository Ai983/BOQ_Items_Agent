from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass
class TextAnnotation:
    text: str
    center: Point
    bbox: Tuple[int, int, int, int]


@dataclass
class ScaleResult:
    px_per_ft: float
    confidence: float
    audit: str


@dataclass
class Room:
    name: str
    polygon: List[Point]
    area_sqft: float
    perimeter_ft: float
    audit: str
    label_source: str = "auto"


@dataclass
class WallSegment:
    start: Point
    end: Point
    kind: str
    audit: str


@dataclass
class DetectedObject:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    audit: str


@dataclass
class QuantityItem:
    item_type: str
    material_type: str
    quantity: float
    unit: str
    audit: str


@dataclass
class PageResult:
    page_id: str
    rooms: List[Room]
    walls: List[WallSegment]
    furniture: List[DetectedObject]
    quantities: List[QuantityItem]
    scale: ScaleResult
    debug: Dict[str, str] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    wall_height_ft: float
    partition_height_ft: float
    partition_sides: int
    conf_thres: float
    iou_thres: float
    room_min_area_sqft: float
    ocr_lang: str
    dpi: int
    wall_finish_material: str
    partition_material: str
    default_floor_material: str
    default_ceiling_material: str
    furniture_material: str
    scale_override: Optional[float] = None
    yolo_seg_model: Optional[str] = None
    yolo_det_model: Optional[str] = None


@dataclass
class Summary:
    total_rooms: int
    total_items: int
    scale_px_per_ft: float
    scale_confidence: float
    warnings: Sequence[str]
    pages: Dict[str, Dict[str, int]]
