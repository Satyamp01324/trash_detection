"""Run SAHI + multi-model YOLO batch inference on floating trash images."""

import argparse
import collections
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from detector import ENSEMBLE_CHOICE, MODEL_OPTIONS, TrashDetector

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "floating_trash_yolo"
DEFAULT_SOURCE = DATASET_DIR / "images" / "test"
DEFAULT_OUT = ROOT / "predictions" / "test_results"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Batch trash detection with SAHI + YOLO ensemble.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Image file or directory.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory for annotated images.")
    parser.add_argument("--model", type=str, default=ENSEMBLE_CHOICE, choices=MODEL_OPTIONS, help="Model selection.")
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="Cross-model merge / NMS IoU threshold.")
    parser.add_argument("--slice-size", type=int, default=384, help="SAHI tile size in pixels.")
    parser.add_argument("--overlap", type=float, default=0.25, help="SAHI tile overlap ratio.")
    parser.add_argument("--upscale", type=int, default=1024, help="Upscale small images up to this max dimension (0=off).")
    parser.add_argument("--postprocess", type=str, default="GREEDYNMM", choices=["GREEDYNMM", "NMM", "NMS"])
    parser.add_argument("--no-sahi", action="store_true", help="Disable SAHI sliced inference.")
    parser.add_argument("--no-filter", action="store_true", help="Disable giant/cluster box filtering.")
    return parser.parse_args()


def collect_images(source: Path):
    if source.is_file():
        return [source]
    return sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main():
    args = parse_args()
    images = collect_images(args.source)
    if not images:
        print(f"No images found at: {args.source}")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    detector = TrashDetector()
    use_sahi = not args.no_sahi

    print(
        f"\nRunning '{args.model}' on {len(images)} image(s) "
        f"(SAHI={'on' if use_sahi else 'off'}, slice={args.slice_size}, "
        f"overlap={args.overlap}, upscale={args.upscale}, conf={args.conf})..."
    )

    summary_records = []
    total_objects = 0

    for img_path in images:
        t0 = time.time()
        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        annotated_rgb, detections = detector.detect(
            image_rgb=img_rgb,
            model_choice=args.model,
            conf=args.conf,
            iou_thresh=args.iou,
            use_sahi=use_sahi,
            slice_size=args.slice_size,
            overlap=args.overlap,
            upscale_target=args.upscale,
            postprocess_type=args.postprocess,
            filter_giant_boxes=not args.no_filter,
        )
        elapsed = time.time() - t0
        total_objects += len(detections)

        out_path = args.out / img_path.name
        cv2.imwrite(str(out_path), cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

        counts = collections.Counter(d["label"] for d in detections)
        sources = collections.Counter(d["source"] for d in detections)
        print(f"  - {img_path.name}: {len(detections)} object(s) in {elapsed:.1f}s -> {dict(counts)}")

        summary_records.append({
            "image": img_path.name,
            "count": len(detections),
            "elapsed_s": round(elapsed, 2),
            "class_counts": dict(counts),
            "source_counts": dict(sources),
            "detections": [
                {
                    "box": d["box"],
                    "label": d["label"],
                    "conf": round(d["conf"], 4),
                    "source": d["source"],
                }
                for d in detections
            ],
        })

    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary_records, indent=2), encoding="utf-8")

    print(f"\n[DONE] Processed {len(images)} image(s), detected {total_objects} total trash object(s).")
    print(f"Annotated images saved to: {args.out.resolve()}")
    print(f"JSON summary saved to:     {summary_path.resolve()}")


if __name__ == "__main__":
    main()
