from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..models import DetectedObject
from ..utils import ensure_dependency, normalize_label, optional_import


def segment(image, model_path: Optional[str], conf_thres: float, iou_thres: float) -> Dict[str, List[np.ndarray]]:
    if not model_path:
        return {}
    ultralytics = optional_import("ultralytics")
    ensure_dependency(ultralytics, "ultralytics")

    model = ultralytics.YOLO(model_path)
    results = model.predict(source=image, conf=conf_thres, iou=iou_thres, verbose=False)
    masks_by_label: Dict[str, List[np.ndarray]] = {}
    for result in results:
        if result.masks is None:
            continue
        masks = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for mask, cls_idx in zip(masks, classes):
            label = normalize_label(model.names.get(int(cls_idx), str(cls_idx)))
            masks_by_label.setdefault(label, []).append(mask)
    return masks_by_label


def detections_from_masks(masks_by_label: Dict[str, List[np.ndarray]]) -> List[DetectedObject]:
    detections: List[DetectedObject] = []
    for label, masks in masks_by_label.items():
        for idx, mask in enumerate(masks):
            ys, xs = np.where(mask > 0)
            if ys.size == 0 or xs.size == 0:
                continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            detections.append(
                DetectedObject(
                    label=label,
                    confidence=1.0,
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                    audit=f"Segmentation mask for {label} idx={idx}",
                )
            )
    return detections
