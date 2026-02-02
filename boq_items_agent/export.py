from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List

from .models import QuantityItem, Room, WallSegment
from .utils import ensure_dependency, optional_import


def export_quantities(path: Path, items: Iterable[QuantityItem]) -> Path:
    if path.suffix.lower() == ".csv":
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Item Type", "Material", "Quantity", "Unit", "Audit"])
            for item in items:
                writer.writerow([item.item_type, item.material_type, item.quantity, item.unit, item.audit])
        return path

    openpyxl = optional_import("openpyxl")
    ensure_dependency(openpyxl, "openpyxl")
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "BOQ"
    sheet.append(["Item Type", "Material", "Quantity", "Unit", "Audit"])
    for item in items:
        sheet.append([item.item_type, item.material_type, item.quantity, item.unit, item.audit])
    workbook.save(path)
    return path


def export_rooms_debug(path: Path, rooms: List[Room]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Room", "Area_sqft", "Perimeter_ft", "Polygon", "Audit"])
        for room in rooms:
            writer.writerow([room.name, room.area_sqft, room.perimeter_ft, room.polygon, room.audit])


def export_walls_debug(path: Path, walls: List[WallSegment]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Kind", "Start", "End", "Audit"])
        for wall in walls:
            writer.writerow([wall.kind, wall.start, wall.end, wall.audit])
