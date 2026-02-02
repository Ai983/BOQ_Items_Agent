from __future__ import annotations

import argparse
from pathlib import Path

from boq_items_agent.io import load_images_from_input
from boq_items_agent.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDF plans to images.")
    parser.add_argument("--input", required=True, help="Input PDF file.")
    parser.add_argument("--output-dir", default="output/pages", help="Output directory.")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for rendering.")
    args = parser.parse_args()

    output_dir = ensure_dir(Path(args.output_dir))
    pages = load_images_from_input(Path(args.input), args.dpi)
    for page_id, image in pages:
        out_path = output_dir / f"{page_id}.png"
        import cv2

        cv2.imwrite(str(out_path), image)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
