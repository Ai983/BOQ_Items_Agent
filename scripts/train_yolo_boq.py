from __future__ import annotations

import argparse
from pathlib import Path

from boq_items_agent.utils import ensure_dependency, optional_import


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO segmentation model for BOQ walls/partitions.")
    parser.add_argument("--data", required=True, help="Path to dataset YAML.")
    parser.add_argument("--model", default="yolov8n-seg.pt", help="Base model or checkpoint.")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", default="", help="Device string (e.g., 0 or cpu).")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint.")
    parser.add_argument("--validate-only", action="store_true", help="Run validation only.")
    parser.add_argument("--project", default="models/boq_seg", help="Project output directory.")
    parser.add_argument("--name", default="train", help="Run name.")
    args = parser.parse_args()

    ultralytics = optional_import("ultralytics")
    ensure_dependency(ultralytics, "ultralytics")

    model = ultralytics.YOLO(args.model)
    project_path = Path(args.project)
    project_path.mkdir(parents=True, exist_ok=True)

    if args.validate_only:
        model.val(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device)
        return

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        resume=args.resume,
        project=str(project_path),
        name=args.name,
    )

    best_path = project_path / args.name / "weights" / "best.pt"
    last_path = project_path / args.name / "weights" / "last.pt"
    if best_path.exists():
        (project_path / "best.pt").write_bytes(best_path.read_bytes())
    if last_path.exists():
        (project_path / "last.pt").write_bytes(last_path.read_bytes())


if __name__ == "__main__":
    main()
