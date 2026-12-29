"""Enhanced SAHI + Multi-Model Gradio Web UI for Floating Trash & Litter Detection."""

import os
import time
from pathlib import Path

import gradio as gr

from detector import (
    ENSEMBLE_CHOICE,
    MODEL_OPTIONS,
    TrashDetector,
    format_summary_markdown,
)

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "floating_trash_yolo"

# Initialize detector (auto-downloads missing model weights and loads YOLO + SAHI wrappers)
DETECTOR = TrashDetector()


def run_detection(
    image,
    model_choice,
    conf,
    iou_thresh,
    use_sahi,
    slice_size,
    overlap,
    upscale_target,
    postprocess_type,
    filter_giant_boxes,
    show_masks,
):
    if image is None:
        return None, "Please upload or select an image."

    t0 = time.time()
    annotated_rgb, detected_items = DETECTOR.detect(
        image_rgb=image,
        model_choice=model_choice,
        conf=float(conf),
        iou_thresh=float(iou_thresh),
        show_masks=bool(show_masks),
        use_sahi=bool(use_sahi),
        slice_size=int(slice_size),
        overlap=float(overlap),
        upscale_target=int(upscale_target),
        postprocess_type=postprocess_type,
        filter_giant_boxes=bool(filter_giant_boxes),
    )
    elapsed = time.time() - t0

    summary_md = format_summary_markdown(
        detected_items=detected_items,
        conf=float(conf),
        use_sahi=bool(use_sahi),
        slice_size=int(slice_size),
        elapsed_s=elapsed,
    )
    return annotated_rgb, summary_md


def main():
    test_dir = DATASET_DIR / "images" / "test"
    example_files = sorted(test_dir.glob("*.jpg")) if test_dir.exists() else []
    if Path("test_crop.jpg").exists():
        example_files.insert(0, Path("test_crop.jpg"))

    examples = [
        [str(p), ENSEMBLE_CHOICE, 0.15, 0.45, True, 384, 0.25, 1024, "GREEDYNMM", True, False]
        for p in example_files[:6]
    ]

    with gr.Blocks(title="Floating Trash & River Litter Detection (SAHI + YOLO)") as demo:
        gr.Markdown(
            "# Floating & Marine Trash Detection (SAHI + YOLO)\n"
            "Detect small, dense, partially submerged, and aerial floating trash using "
            "**SAHI (Slicing Aided Hyper Inference)** combined with a multi-model YOLO ensemble "
            "(Floating Plastic YOLOv8 + TACO 60-class YOLO11-Seg + TUD-GV Floating Litter YOLO26s + "
            "Deep-Sea Marine Debris YOLOv8-Seg)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="numpy", label="Input Photo (Water / River / Shoreline)")
                model_dropdown = gr.Dropdown(
                    choices=MODEL_OPTIONS,
                    value=ENSEMBLE_CHOICE,
                    label="Detection Model",
                )
                with gr.Row():
                    conf_slider = gr.Slider(0.05, 0.80, value=0.15, step=0.01, label="Confidence Threshold")
                    iou_slider = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="NMS / Merge IoU")

                with gr.Accordion("SAHI Sliced Inference Settings", open=True):
                    use_sahi_chk = gr.Checkbox(
                        value=True,
                        label="Enable SAHI Sliced Inference (recommended for small/dense trash)",
                    )
                    with gr.Row():
                        slice_slider = gr.Slider(256, 640, value=384, step=32, label="Slice Size (px)")
                        overlap_slider = gr.Slider(0.10, 0.50, value=0.25, step=0.05, label="Tile Overlap Ratio")
                    with gr.Row():
                        upscale_slider = gr.Slider(
                            0, 1536, value=1024, step=128,
                            label="Upscale Small Images To (0 = off)",
                        )
                        postprocess_dropdown = gr.Dropdown(
                            choices=["GREEDYNMM", "NMM", "NMS"],
                            value="GREEDYNMM",
                            label="SAHI Merge Strategy",
                        )
                    filter_giant_chk = gr.Checkbox(
                        value=True,
                        label="Filter giant background / enclosing cluster boxes",
                    )

                show_masks_chk = gr.Checkbox(
                    value=False,
                    label="Show Segmentation Masks (single seg models only)",
                )
                submit_btn = gr.Button("Detect Trash", variant="primary")

            with gr.Column(scale=1):
                output_image = gr.Image(type="numpy", label="Detection Output (Annotated Boxes)")
                summary_output = gr.Markdown(label="Detection Breakdown")

        all_inputs = [
            input_image,
            model_dropdown,
            conf_slider,
            iou_slider,
            use_sahi_chk,
            slice_slider,
            overlap_slider,
            upscale_slider,
            postprocess_dropdown,
            filter_giant_chk,
            show_masks_chk,
        ]

        if examples:
            gr.Examples(
                examples=examples,
                inputs=all_inputs,
                outputs=[output_image, summary_output],
                fn=run_detection,
                cache_examples=False,
            )

        submit_btn.click(
            fn=run_detection,
            inputs=all_inputs,
            outputs=[output_image, summary_output],
        )

    share = os.getenv("GRADIO_SHARE", "").lower() in ("1", "true", "yes")
    print("\nStarting SAHI-Enhanced Gradio App on http://127.0.0.1:7860 ...")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=share)


if __name__ == "__main__":
    main()
