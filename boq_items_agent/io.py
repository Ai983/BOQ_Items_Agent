from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from .utils import ensure_dependency, optional_import


def load_images_from_input(input_path: Path, dpi: int):
    pdf2image = optional_import("pdf2image")
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")

    if input_path.suffix.lower() == ".pdf":
        ensure_dependency(pdf2image, "pdf2image")
        images = pdf2image.convert_from_path(str(input_path), dpi=dpi)
        return [(f"page_{idx+1}", cv2.cvtColor(image, cv2.COLOR_RGB2BGR)) for idx, image in enumerate(images)]
    image = cv2.imread(str(input_path))
    if image is None:
        raise RuntimeError(f"Unable to read image: {input_path}")
    return [(input_path.stem, image)]


def resolve_output_path(output_path: Path, default_name: str) -> Path:
    if output_path.is_dir():
        return output_path / default_name
    if output_path.suffix:
        return output_path
    return output_path.with_suffix(".xlsx")
