# BOQ Items Agent

AI-assisted Quantity Takeoff / BOQ generator for 2D architectural plans (PDF/images). The pipeline extracts rooms, wall/partition quantities, and furniture counts with audit trails and debug overlays.

## Key Features

- **Scale calibration** from dimension annotations (OCR + nearest dimension line). Scale notes like `1:100` are detected but **not** treated as px/ft.
- **Room extraction** via wall masks, gap closing, and free-space flood fill.
- **Wall/partition measurement** using segmentation masks + skeletonization.
- **Audit trail** on every computed quantity.
- **Debug overlays** saved to `output/debug/page_*/`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Install Tesseract separately and ensure it is available on PATH.

## Inference (CLI)

```bash
python -m boq_items_agent.cli \
  --input sample_plans/plan.pdf \
  --output output/boq_output.xlsx \
  --wall-height 9 \
  --partition-height 9 \
  --partition-sides 2 \
  --yolo-seg-model models/boq_seg/best.pt \
  --yolo-det-model models/boq_det/best.pt \
  --conf-thres 0.25 \
  --iou-thres 0.45 \
  --room-min-area-sqft 15 \
  --debug
```

Outputs:

- `output/boq_output.xlsx` (or CSV if `--output` ends with `.csv`)
- `output/rooms_debug.csv`, `output/walls_debug.csv` (when `--debug`)
- `output/debug/page_*/rooms_overlay.png`
- `output/debug/page_*/walls_overlay.png`
- `output/debug/page_*/scale_overlay.png`

### Manual scale override

If calibration fails, supply `--scale` (px/ft). The audit trail will record the override.

## Training (YOLO Segmentation)

Dataset template lives at `data/boq.yaml`.

```bash
python scripts/train_yolo_boq.py \
  --data data/boq.yaml \
  --model yolov8n-seg.pt \
  --epochs 200 \
  --imgsz 1024 \
  --batch 8 \
  --device 0
```

Outputs:
- `models/boq_seg/best.pt`
- `models/boq_seg/last.pt`

## Dataset Utilities

Validate labels and visualize annotations:

```bash
python scripts/yolo_utils.py --data data/boq.yaml
python scripts/yolo_utils.py --data data/boq.yaml --visualize \
  --image data/images/val/example.png \
  --label data/labels/val/example.txt \
  --output output/annotation_vis.png
```

## Debug Overlay Explanation

- **rooms_overlay.png**: room polygons + labels
- **walls_overlay.png**: skeletonized wall/partition runs (summary)
- **scale_overlay.png**: px/ft calibration summary

## Notes & Assumptions

- Wall finish area is computed as `room perimeter * wall height`.
- Partition area is computed as `partition length * partition height * sides`.
- If segmentation models are missing, the pipeline continues with warnings and reduced quantities.

