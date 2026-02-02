from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from .models import ScaleResult, TextAnnotation
from .utils import ensure_dependency, optional_import

DIMENSION_PATTERN = re.compile(
    r"(?P<feet>\d+(?:\.\d+)?)\s*(?:'|ft)\s*[-\s]?(?:(?P<inches>\d+(?:\.\d+)?)\s*(?:\"|in))?",
    re.I,
)
SCALE_PATTERN = re.compile(r"scale\s*[:=]?\s*(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)", re.I)


@dataclass
class DimensionMatch:
    text: str
    feet: float
    center: Tuple[float, float]
    bbox: Tuple[int, int, int, int]


def parse_dimension_text(text: str) -> Optional[float]:
    match = DIMENSION_PATTERN.search(text)
    if not match:
        return None
    feet = float(match.group("feet"))
    inches = float(match.group("inches") or 0.0)
    return feet + inches / 12.0


def parse_scale_note(text: str) -> Optional[Tuple[float, float]]:
    match = SCALE_PATTERN.search(text)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def _find_dimension_matches(texts: Iterable[TextAnnotation]) -> List[DimensionMatch]:
    matches: List[DimensionMatch] = []
    for annotation in texts:
        length_ft = parse_dimension_text(annotation.text)
        if length_ft is None:
            continue
        matches.append(
            DimensionMatch(
                text=annotation.text,
                feet=length_ft,
                center=annotation.center,
                bbox=annotation.bbox,
            )
        )
    return matches


def calibrate_scale(image, texts: List[TextAnnotation], scale_override: Optional[float] = None) -> ScaleResult:
    if scale_override:
        return ScaleResult(
            px_per_ft=scale_override,
            confidence=1.0,
            audit=f"Manual scale override px_per_ft={scale_override}.",
        )

    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    dimension_matches = _find_dimension_matches(texts)
    if not dimension_matches:
        return ScaleResult(
            px_per_ft=1.0,
            confidence=0.1,
            audit="No dimension text found. Defaulting to 1.0 px/ft (low confidence).",
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180, threshold=80, minLineLength=40, maxLineGap=15)

    if lines is None:
        return ScaleResult(
            px_per_ft=1.0,
            confidence=0.1,
            audit="Dimension text found but no nearby line segments detected. Defaulting to 1.0 px/ft.",
        )

    best_score = -1.0
    best_px_per_ft = None
    best_text = ""

    for match in dimension_matches:
        cx, cy = match.center
        for x1, y1, x2, y2 in lines[:, 0]:
            midx = (x1 + x2) / 2.0
            midy = (y1 + y2) / 2.0
            distance = math.dist((cx, cy), (midx, midy))
            if distance > 200:
                continue
            length_px = math.dist((x1, y1), (x2, y2))
            if length_px < 10:
                continue
            px_per_ft = length_px / max(match.feet, 1e-6)
            score = length_px / (1.0 + distance)
            if score > best_score:
                best_score = score
                best_px_per_ft = px_per_ft
                best_text = match.text

    if best_px_per_ft is None:
        return ScaleResult(
            px_per_ft=1.0,
            confidence=0.1,
            audit="Dimension text found but no matching line segments within range. Defaulting to 1.0 px/ft.",
        )

    scale_notes = [parse_scale_note(t.text) for t in texts]
    scale_notes = [note for note in scale_notes if note]
    note_message = ""
    if scale_notes:
        note_message = (
            " Scale note detected but not used for calibration (to avoid px/ft misinterpretation)."
        )

    return ScaleResult(
        px_per_ft=best_px_per_ft,
        confidence=min(1.0, 0.5 + best_score / 500.0),
        audit=(
            f"Scale calibrated from dimension text '{best_text}' using nearest line segment."
            f" px_per_ft={best_px_per_ft:.2f}.{note_message}"
        ),
    )
