from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import yaml

from boq_items_agent.utils import ensure_dependency, optional_import


def load_yaml(path: Path):
    with path.open("r") as handle:
        return yaml.safe_load(handle)


def validate_labels(dataset_yaml: Path) -> None:
    data = load_yaml(dataset_yaml)
    names = data.get("names", [])
    missing = []
    for split in ("train", "val"):
        label_dir = Path(data.get(split, "")) / "labels"
        if not label_dir.exists():
            missing.append(str(label_dir))
    if missing:
        raise RuntimeError(f"Missing label directories: {missing}")
    print(f"Dataset classes: {names}")


def visualize_annotations(image_path: Path, label_path: Path, names: List[str], output_path: Path) -> None:
    cv2 = optional_import("cv2")
    ensure_dependency(cv2, "opencv-python")
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Unable to read image {image_path}")
    h, w = image.shape[:2]
    with label_path.open("r") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            x, y, bw, bh = map(float, parts[1:5])
            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)
            label = names[cls_id] if cls_id < len(names) else str(cls_id)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(str(output_path), image)
    print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO dataset utilities.")
    parser.add_argument("--data", required=True, help="Dataset YAML.")
    parser.add_argument("--visualize", action="store_true", help="Visualize a single annotation.")
    parser.add_argument("--image", help="Image path for visualization.")
    parser.add_argument("--label", help="Label path for visualization.")
    parser.add_argument("--output", default="output/annotation_vis.png", help="Output visualization path.")
    args = parser.parse_args()

    data = load_yaml(Path(args.data))
    names = data.get("names", [])
    validate_labels(Path(args.data))

    if args.visualize:
        if not args.image or not args.label:
            raise RuntimeError("--image and --label are required for visualization.")
        visualize_annotations(Path(args.image), Path(args.label), names, Path(args.output))


if __name__ == "__main__":
    main()
