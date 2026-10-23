"""
frame_strip.py — Manual-labelling aid: consecutive original frames with numbers.

Writes zoomed grids of every original frame in [start, end] so a person can
find the first frame with visible front-foot ground contact.  The output is a
SEARCH RANGE for inspection, not a label.

Example (one line, PowerShell or bash):
    python src/frame_strip.py --input VIDEO --start 1580 --end 1650 --crop 180,250,320,180 --out outputs/manual_strip
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from annotator import save_inspection_strip
from video_io import VideoReader, parse_roi, validate_roi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Consecutive-frame strip for manual FFC labelling.")
    ap.add_argument("--input", "-i", type=Path, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--crop", default=None, help="'x,y,w,h' in original pixels (optional).")
    ap.add_argument("--out", type=Path, default=Path("outputs/manual_strip"),
                    help="Output file prefix.")
    ap.add_argument("--per-image", type=int, default=24)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--upscale", type=float, default=2.0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    if args.end < args.start or args.start < 0:
        logging.error("Invalid range %d..%d", args.start, args.end)
        return 2
    try:
        reader = VideoReader(args.input)
        crop = parse_roi(args.crop)
        if crop:
            validate_roi(crop, reader.meta.width, reader.meta.height)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logging.error("%s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames = reader.read_frames(range(args.start, args.end + 1))
    if not frames:
        logging.error("No frames decoded in range %d..%d", args.start, args.end)
        return 3
    paths = save_inspection_strip(frames, args.start, args.end, crop, args.out,
                                  per_image=args.per_image, cols=args.cols, upscale=args.upscale)
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
