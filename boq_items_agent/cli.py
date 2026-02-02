from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from . import debug_viz, export, io, ocr, plan_geometry, quantities, scale
from .detectors import yolo_detect, yolo_segment
from .models import PageResult, PipelineConfig, Summary
from .utils import ensure_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BOQ Items Agent")
    parser.add_argument("--input", required=True, help="Input PDF or image file.")
    parser.add_argument("--output", default="output/boq_output.xlsx", help="Output BOQ file path.")
    parser.add_argument("--debug", action="store_true", help="Enable debug outputs (CSV + overlays).")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for PDF rendering.")
    parser.add_argument("--ocr-lang", default="eng", help="Tesseract OCR language.")
    parser.add_argument("--scale", type=float, default=None, help="Manual scale override (px/ft).")
    parser.add_argument("--wall-height", type=float, default=9.0, help="Wall height in feet.")
    parser.add_argument("--partition-height", type=float, default=9.0, help="Partition height in feet.")
    parser.add_argument("--partition-sides", type=int, default=2, help="Partition sides (1 or 2).")
    parser.add_argument("--yolo-seg-model", default=None, help="YOLO segmentation model path for walls/partitions.")
    parser.add_argument("--yolo-det-model", default=None, help="YOLO detection model path for furniture.")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="YOLO IoU threshold.")
    parser.add_argument("--room-min-area-sqft", type=float, default=15.0, help="Minimum room area in sqft.")
    parser.add_argument("--default-floor-material", default="Flooring", help="Default floor material.")
    parser.add_argument("--default-ceiling-material", default="Ceiling", help="Default ceiling material.")
    parser.add_argument("--wall-finish-material", default="Paint", help="Wall finish material.")
    parser.add_argument("--partition-material", default="Gypsum", help="Partition material.")
    parser.add_argument("--furniture-material", default="Furniture", help="Default furniture material label.")
    return parser


def run_pipeline(config: PipelineConfig, input_path: Path, output_path: Path, debug: bool) -> Summary:
    output_dir = output_path.parent
    ensure_dir(output_dir)
    pages = io.load_images_from_input(input_path, config.dpi)
    page_results: List[PageResult] = []
    warnings: List[str] = []
    all_rooms = []
    all_walls = []

    for page_id, image in pages:
        text_annotations = ocr.extract_text(image, config.ocr_lang)
        scale_result = scale.calibrate_scale(image, text_annotations, config.scale_override)
        wall_mask = plan_geometry.build_wall_mask(image)
        rooms = plan_geometry.extract_rooms(
            image,
            wall_mask,
            text_annotations,
            scale_result.px_per_ft,
            config.room_min_area_sqft,
        )
        for idx, room in enumerate(rooms, start=1):
            if not room.name:
                room.name = f"Room-{idx}"
                room.label_source = "auto"

        masks_by_label = yolo_segment.segment(image, config.yolo_seg_model, config.conf_thres, config.iou_thres)
        walls, lengths_ft = quantities.compute_wall_segments_from_masks(masks_by_label, scale_result.px_per_ft)
        if not masks_by_label:
            warnings.append(f"No segmentation model provided or masks returned for page {page_id}.")

        furniture = yolo_detect.detect(image, config.yolo_det_model, config.conf_thres, config.iou_thres)
        if not furniture:
            warnings.append(f"No furniture detections for page {page_id}.")

        qty_items: List = []
        qty_items.extend(
            quantities.compute_room_quantities(
                rooms,
                config.wall_height_ft,
                config.default_floor_material,
                config.default_ceiling_material,
                config.wall_finish_material,
            )
        )
        qty_items.extend(
            quantities.compute_partition_quantities(
                lengths_ft,
                partition_label="partition",
                partition_height_ft=config.partition_height_ft,
                partition_sides=config.partition_sides,
                partition_material=config.partition_material,
            )
        )
        qty_items.extend(
            quantities.compute_furniture_quantities(
                furniture,
                config.furniture_material,
                config.conf_thres,
            )
        )

        debug_paths: Dict[str, str] = {}
        if debug:
            debug_paths = debug_viz.collect_debug_paths(page_id, output_dir)
            debug_viz.draw_rooms_overlay(image, rooms, Path(debug_paths["rooms_overlay"]))
            debug_viz.draw_walls_overlay(image, walls, Path(debug_paths["walls_overlay"]))
            debug_viz.draw_scale_overlay(image, scale_result, Path(debug_paths["scale_overlay"]))
            all_rooms.extend(rooms)
            all_walls.extend(walls)

        page_results.append(
            PageResult(
                page_id=page_id,
                rooms=rooms,
                walls=walls,
                furniture=furniture,
                quantities=qty_items,
                scale=scale_result,
                debug=debug_paths,
            )
        )

    all_items = [item for page in page_results for item in page.quantities]
    export.export_quantities(output_path, all_items)
    if debug:
        export.export_rooms_debug(output_dir / "rooms_debug.csv", all_rooms)
        export.export_walls_debug(output_dir / "walls_debug.csv", all_walls)

    page_summary = {
        page.page_id: {
            "rooms": len(page.rooms),
            "walls": len(page.walls),
            "furniture": len(page.furniture),
            "items": len(page.quantities),
        }
        for page in page_results
    }

    summary = Summary(
        total_rooms=sum(len(p.rooms) for p in page_results),
        total_items=len(all_items),
        scale_px_per_ft=page_results[0].scale.px_per_ft if page_results else 1.0,
        scale_confidence=page_results[0].scale.confidence if page_results else 0.0,
        warnings=warnings,
        pages=page_summary,
    )
    print(json.dumps(summary.__dict__, indent=2))
    return summary


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = PipelineConfig(
        wall_height_ft=args.wall_height,
        partition_height_ft=args.partition_height,
        partition_sides=args.partition_sides,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        room_min_area_sqft=args.room_min_area_sqft,
        ocr_lang=args.ocr_lang,
        dpi=args.dpi,
        wall_finish_material=args.wall_finish_material,
        partition_material=args.partition_material,
        default_floor_material=args.default_floor_material,
        default_ceiling_material=args.default_ceiling_material,
        furniture_material=args.furniture_material,
        scale_override=args.scale,
        yolo_seg_model=args.yolo_seg_model,
        yolo_det_model=args.yolo_det_model,
    )

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path = io.resolve_output_path(output_path, "boq_output.xlsx")
    run_pipeline(config, input_path, output_path, args.debug)


if __name__ == "__main__":
    main()
