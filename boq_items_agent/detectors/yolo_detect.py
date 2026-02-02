from __future__ import annotations

from typing import List, Optional

from ..models import DetectedObject
from ..utils import ensure_dependency, normalize_label, optional_import


def detect(image, model_path: Optional[str], conf_thres: float, iou_thres: float) -> List[DetectedObject]:
    if not model_path:
        return []
    ultralytics = optional_import("ultralytics")
    ensure_dependency(ultralytics, "ultralytics")

    model = ultralytics.YOLO(model_path)
    results = model.predict(source=image, conf=conf_thres, iou=iou_thres, verbose=False)
    detections: List[DetectedObject] = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_idx = int(box.cls.cpu().numpy())
            label = normalize_label(model.names.get(cls_idx, str(cls_idx)))
            conf = float(box.conf.cpu().numpy())
            x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]
            detections.append(
                DetectedObject(
                    label=label,
                    confidence=conf,
                    bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                    audit=f"YOLO det conf={conf:.2f}",
                )
            )
    return detections
