from __future__ import annotations

from typing import List

from .models import TextAnnotation
from .utils import ensure_dependency, optional_import


def extract_text(image, ocr_lang: str) -> List[TextAnnotation]:
    cv2 = optional_import("cv2")
    pytesseract = optional_import("pytesseract")
    ensure_dependency(cv2, "opencv-python")
    ensure_dependency(pytesseract, "pytesseract")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    data = pytesseract.image_to_data(rgb, lang=ocr_lang, output_type=pytesseract.Output.DICT)
    annotations: List[TextAnnotation] = []
    for text, x, y, w, h in zip(
        data.get("text", []),
        data.get("left", []),
        data.get("top", []),
        data.get("width", []),
        data.get("height", []),
    ):
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        center = (x + w / 2.0, y + h / 2.0)
        annotations.append(TextAnnotation(text=cleaned, center=center, bbox=(x, y, w, h)))
    return annotations
