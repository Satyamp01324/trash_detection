"""Shared SAHI + Multi-Model YOLO Trash Detection Engine."""

import collections
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO

from download_models import ensure_models

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# Default UI / CLI model labels mapped to model keys
MODEL_KEYS = {
    "Floating Plastic & Litter (YOLOv8)": "floating_plastic",
    "TACO Waste & Litter (YOLO11-Seg)": "taco_seg",
    "TUD-GV Floating Litter (YOLO26s)": "tudgv_litter",
    "Deep-Sea Seabed Debris (YOLOv8-Seg)": "marine_seg",
    "TACO Waste & Bottles (YOLO11)": "taco_legacy",
}

ENSEMBLE_CHOICE = "SAHI Multi-Model Ensemble (Best Recall)"
LEGACY_COMBINED_CHOICE = "Combined Detector (Floating Plastic + TACO Bottles)"

MODEL_OPTIONS = [
    ENSEMBLE_CHOICE,
    "Floating Plastic & Litter (YOLOv8)",
    "TACO Waste & Litter (YOLO11-Seg)",
    "TUD-GV Floating Litter (YOLO26s)",
    "Deep-Sea Seabed Debris (YOLOv8-Seg)",
    LEGACY_COMBINED_CHOICE,
    "TACO Waste & Bottles (YOLO11)",
]

MODEL_SPECS: Dict[str, dict] = {
    "floating_plastic": {
        "filename": "floating_plastic_yolov8.pt",
        "source": "Floating Plastic (YOLOv8)",
        "color": (0, 220, 0),       # Bright Green (BGR)
        "trash_only_prefix": None,
        "ensemble_slice": 320,      # Finer tiling boosts small bottle/cup recall
        "ensemble_std_pred": True,
    },
    "taco_seg": {
        "filename": "taco_yolo11s_seg.pt",
        "source": "TACO (YOLO11-Seg)",
        "color": (255, 165, 0),     # Sky Blue (BGR)
        "trash_only_prefix": None,
        "ensemble_slice": 384,
        "ensemble_std_pred": True,
    },
    "tudgv_litter": {
        "filename": "tudgv_floating_litter_yolo26s.pt",
        "source": "TUD-GV Litter (YOLO26s)",
        "color": (0, 235, 255),     # Yellow (BGR)
        "trash_only_prefix": None,
        "ensemble_slice": 384,
        "ensemble_std_pred": True,
    },
    "marine_seg": {
        "filename": "marine_seabed_yolov8seg.pt",
        "source": "Marine Debris (YOLOv8-Seg)",
        "color": (255, 0, 255),     # Magenta (BGR)
        "trash_only_prefix": "trash_",
        "ensemble_slice": 384,
        # Avoid full-frame background false positives on shoreline bushes/people
        "ensemble_std_pred": False,
    },
    "taco_legacy": {
        "filename": "taco_yolo11s.pt",
        "source": "TACO (YOLO11)",
        "color": (0, 165, 255),     # Orange (BGR)
        "trash_only_prefix": None,
        "ensemble_slice": 384,
        "ensemble_std_pred": True,
    },
}

ENSEMBLE_MEMBERS = ["floating_plastic", "taco_seg", "tudgv_litter", "marine_seg"]

PALETTE = [
    (0, 220, 0),     # Bright Green
    (255, 165, 0),   # Blue-Cyan
    (0, 235, 255),   # Yellow
    (255, 0, 255),   # Magenta
    (0, 165, 255),   # Orange
    (255, 200, 0),   # Cyan
    (50, 120, 255),  # Coral
]


def _default_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _box_area(box: List[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _iou(a: List[float], b: List[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _contains_ratio(outer: List[float], inner: List[float]) -> float:
    x1, y1 = max(outer[0], inner[0]), max(outer[1], inner[1])
    x2, y2 = min(outer[2], inner[2]), min(outer[3], inner[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ai = _box_area(inner)
    return inter / ai if ai > 0.0 else 0.0


def filter_and_merge_detections(
    items: List[dict],
    img_w: int,
    img_h: int,
    merge_iou: float = 0.45,
    filter_giant_boxes: bool = True,
    max_box_area_ratio: float = 0.22,
) -> List[dict]:
    """Deduplicate overlapping detections across models and drop enclosing cluster boxes."""
    if not items:
        return []

    filtered = list(items)
    if filter_giant_boxes:
        img_area = max(1.0, float(img_w * img_h))
        filtered = [it for it in filtered if _box_area(it["box"]) / img_area <= max_box_area_ratio]

    # Class-agnostic NMS preferring higher confidence detections
    filtered.sort(key=lambda x: x["conf"], reverse=True)
    kept: List[dict] = []
    for it in filtered:
        if any(_iou(it["box"], existing["box"]) > merge_iou for existing in kept):
            continue
        kept.append(it)

    if not filter_giant_boxes:
        return kept

    # Drop large enclosing boxes that wrap >=2 smaller distinct detections
    final: List[dict] = []
    for i, outer in enumerate(kept):
        oa = _box_area(outer["box"])
        contained = 0
        for j, inner in enumerate(kept):
            if i == j:
                continue
            ia = _box_area(inner["box"])
            if ia * 2.2 <= oa and _contains_ratio(outer["box"], inner["box"]) >= 0.75:
                contained += 1
        if contained >= 2:
            continue
        final.append(outer)
    return final


class TrashDetector:
    """Manages YOLO and SAHI-wrapped models for single or ensemble trash detection."""

    def __init__(self, device: Optional[str] = None, auto_download: bool = True):
        if auto_download:
            ensure_models()
        self.device = device or _default_device()
        self.yolo_models: Dict[str, YOLO] = {}
        self.sahi_models: Dict[str, object] = {}
        self._load_models()

    def _load_models(self):
        print(f"Loading detection models on device='{self.device}'...")
        for key, spec in MODEL_SPECS.items():
            path = MODELS_DIR / spec["filename"]
            if not path.exists():
                print(f"⚠ Missing model weights for {key}: {path}")
                continue
            try:
                print(f"Loading {spec['source']} from {path.name}...")
                self.yolo_models[key] = YOLO(str(path))
                self.sahi_models[key] = AutoDetectionModel.from_pretrained(
                    model_type="ultralytics",
                    model_path=str(path),
                    confidence_threshold=0.15,
                    device=self.device,
                    image_size=640,
                )
            except Exception as e:
                print(f"Could not load {spec['source']}: {e}")

    def available_ensemble_keys(self) -> List[str]:
        return [k for k in ENSEMBLE_MEMBERS if k in self.sahi_models]

    def _upscale_if_small(self, image_rgb: np.ndarray, upscale_target: int) -> Tuple[np.ndarray, float]:
        h, w = image_rgb.shape[:2]
        if upscale_target <= 0 or max(w, h) >= upscale_target:
            return image_rgb, 1.0
        scale = float(upscale_target) / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = np.array(Image.fromarray(image_rgb).resize((new_w, new_h), Image.BICUBIC))
        return resized, scale

    def _run_single_model(
        self,
        key: str,
        image_rgb: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        conf: float,
        iou_thresh: float,
        use_sahi: bool,
        slice_size: int,
        overlap: float,
        postprocess_type: str,
        is_ensemble: bool,
        show_masks: bool,
    ) -> Tuple[List[dict], Optional[object], Optional[np.ndarray]]:
        spec = MODEL_SPECS[key]
        prefix = spec["trash_only_prefix"]
        items: List[dict] = []
        seg_result = None
        mask_overlay = None

        if use_sahi and key in self.sahi_models:
            dm = self.sahi_models[key]
            dm.confidence_threshold = float(conf)

            # Use finer slice for dense floating_plastic inside ensemble if default/larger slice selected
            eff_slice = int(slice_size)
            if is_ensemble and key == "floating_plastic" and eff_slice > spec["ensemble_slice"]:
                eff_slice = spec["ensemble_slice"]
            h_up, w_up = image_rgb.shape[:2]
            eff_slice_h = min(eff_slice, h_up)
            eff_slice_w = min(eff_slice, w_up)
            std_pred = spec["ensemble_std_pred"] if is_ensemble else True

            result = get_sliced_prediction(
                image_rgb,
                dm,
                slice_height=eff_slice_h,
                slice_width=eff_slice_w,
                overlap_height_ratio=float(overlap),
                overlap_width_ratio=float(overlap),
                postprocess_type=postprocess_type,
                postprocess_match_metric="IOS",
                postprocess_match_threshold=0.5,
                perform_standard_pred=std_pred,
                verbose=0,
            )

            for pred in result.object_prediction_list:
                label = pred.category.name
                if prefix and not label.startswith(prefix):
                    continue
                bx = pred.bbox.to_xyxy()
                x1, y1, x2, y2 = [
                    max(0, min(orig_w, int(round(bx[0] / scale)))),
                    max(0, min(orig_h, int(round(bx[1] / scale)))),
                    max(0, min(orig_w, int(round(bx[2] / scale)))),
                    max(0, min(orig_h, int(round(bx[3] / scale)))),
                ]
                if x2 <= x1 or y2 <= y1:
                    continue
                items.append({
                    "box": [x1, y1, x2, y2],
                    "label": label,
                    "cls_id": int(pred.category.id),
                    "conf": float(pred.score.value),
                    "source": spec["source"],
                    "color": spec["color"],
                })
                if show_masks and getattr(pred, "mask", None) is not None and not is_ensemble:
                    try:
                        bm = pred.mask.bool_mask
                        if bm is not None and bm.shape[:2] == (h_up, w_up):
                            if mask_overlay is None:
                                mask_overlay = np.zeros((h_up, w_up), dtype=bool)
                            mask_overlay |= bm.astype(bool)
                    except Exception:
                        pass
        elif key in self.yolo_models:
            model = self.yolo_models[key]
            img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            r = model.predict(
                img_bgr,
                conf=float(conf),
                iou=float(iou_thresh),
                max_det=1000,
                verbose=False,
            )[0]
            seg_result = r if not is_ensemble else None
            for b in r.boxes:
                cls_id = int(b.cls[0])
                label = model.names[cls_id]
                if prefix and not label.startswith(prefix):
                    continue
                bx = b.xyxy[0].tolist()
                x1, y1, x2, y2 = [
                    max(0, min(orig_w, int(round(bx[0] / scale)))),
                    max(0, min(orig_h, int(round(bx[1] / scale)))),
                    max(0, min(orig_w, int(round(bx[2] / scale)))),
                    max(0, min(orig_h, int(round(bx[3] / scale)))),
                ]
                if x2 <= x1 or y2 <= y1:
                    continue
                items.append({
                    "box": [x1, y1, x2, y2],
                    "label": label,
                    "cls_id": cls_id,
                    "conf": float(b.conf[0]),
                    "source": spec["source"],
                    "color": spec["color"],
                })

        return items, seg_result, mask_overlay

    def detect(
        self,
        image_rgb: np.ndarray,
        model_choice: str = ENSEMBLE_CHOICE,
        conf: float = 0.15,
        iou_thresh: float = 0.45,
        show_masks: bool = False,
        use_sahi: bool = True,
        slice_size: int = 384,
        overlap: float = 0.25,
        upscale_target: int = 1024,
        postprocess_type: str = "GREEDYNMM",
        filter_giant_boxes: bool = True,
    ) -> Tuple[np.ndarray, List[dict]]:
        """Run detection and return (annotated_rgb_image, detections_list)."""
        orig_h, orig_w = image_rgb.shape[:2]
        work_rgb, scale = self._upscale_if_small(image_rgb, upscale_target if use_sahi else 0)

        is_ensemble = model_choice in (ENSEMBLE_CHOICE, LEGACY_COMBINED_CHOICE)
        if model_choice == ENSEMBLE_CHOICE:
            keys = self.available_ensemble_keys()
        elif model_choice == LEGACY_COMBINED_CHOICE:
            keys = [k for k in ("floating_plastic", "taco_legacy") if k in self.sahi_models or k in self.yolo_models]
        else:
            mapped = MODEL_KEYS.get(model_choice)
            keys = [mapped] if mapped and (mapped in self.sahi_models or mapped in self.yolo_models) else []

        all_items: List[dict] = []
        seg_result = None
        mask_overlay = None

        for key in keys:
            items, sr, mo = self._run_single_model(
                key=key,
                image_rgb=work_rgb,
                orig_w=orig_w,
                orig_h=orig_h,
                scale=scale,
                conf=conf,
                iou_thresh=iou_thresh,
                use_sahi=use_sahi,
                slice_size=slice_size,
                overlap=overlap,
                postprocess_type=postprocess_type,
                is_ensemble=is_ensemble,
                show_masks=show_masks,
            )
            all_items.extend(items)
            if sr is not None:
                seg_result = sr
            if mo is not None:
                mask_overlay = mo

        if is_ensemble:
            detected_items = filter_and_merge_detections(
                all_items,
                img_w=orig_w,
                img_h=orig_h,
                merge_iou=float(iou_thresh),
                filter_giant_boxes=filter_giant_boxes,
            )
        else:
            detected_items = sorted(all_items, key=lambda x: x["conf"], reverse=True)

        # Render on crisp display scale (upscale tiny source images for readable boxes/labels)
        annotated_rgb = draw_detections(
            image_rgb=image_rgb,
            boxes_data=detected_items,
            show_masks=show_masks,
            result_seg=seg_result,
            mask_overlay=mask_overlay,
        )
        return annotated_rgb, detected_items


def draw_detections(
    image_rgb: np.ndarray,
    boxes_data: List[dict],
    show_masks: bool = False,
    result_seg=None,
    mask_overlay: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw crisp bounding boxes, label pills, and optional masks on an RGB image."""
    orig_h, orig_w = image_rgb.shape[:2]
    vis_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Optional non-SAHI Ultralytics segmentation overlay
    if show_masks and result_seg is not None and getattr(result_seg, "masks", None) is not None:
        try:
            vis_bgr = result_seg.plot(boxes=False)
            if vis_bgr.shape[:2] != (orig_h, orig_w):
                vis_bgr = cv2.resize(vis_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            pass
    elif show_masks and mask_overlay is not None:
        try:
            mask_resized = cv2.resize(
                mask_overlay.astype(np.uint8),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            tint = vis_bgr.copy()
            tint[mask_resized] = (255, 0, 255)
            vis_bgr = cv2.addWeighted(tint, 0.30, vis_bgr, 0.70, 0)
        except Exception:
            pass

    # Upscale tiny images solely for crisp box/text rendering
    disp_scale = 1.0
    if max(orig_w, orig_h) < 1024:
        disp_scale = 1024.0 / float(max(orig_w, orig_h))
        disp_w = int(round(orig_w * disp_scale))
        disp_h = int(round(orig_h * disp_scale))
        vis_bgr = cv2.resize(vis_bgr, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
    else:
        disp_h, disp_w = orig_h, orig_w

    dense = len(boxes_data) >= 25
    font_scale = 0.34 if dense else 0.44
    thickness = 1 if dense else 2

    for item in boxes_data:
        x1, y1, x2, y2 = [int(round(v * disp_scale)) for v in item["box"]]
        color = item.get("color") or PALETTE[item["cls_id"] % len(PALETTE)]
        label = f"{item['label']} {item['conf']:.2f}"

        cv2.rectangle(vis_bgr, (x1, y1), (x2, y2), color, thickness)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        bg_y1 = max(y1 - th - 5, 0)
        bg_y2 = max(bg_y1 + th + 5, y1)
        cv2.rectangle(vis_bgr, (x1, bg_y1), (min(x1 + tw + 4, disp_w), bg_y2), color, -1)
        cv2.putText(
            vis_bgr,
            label,
            (x1 + 2, min(bg_y2 - 3, disp_h - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)


def format_summary_markdown(
    detected_items: List[dict],
    conf: float,
    use_sahi: bool,
    slice_size: int,
    elapsed_s: Optional[float] = None,
) -> str:
    """Build a readable markdown summary of detected trash objects."""
    mode = f"SAHI ({slice_size}px tiles)" if use_sahi else "Standard YOLO"
    timing = f" in **{elapsed_s:.1f}s**" if elapsed_s is not None else ""

    if not detected_items:
        return (
            f"### No trash objects detected at confidence threshold `{conf:.2f}` ({mode}){timing}\n\n"
            f"> **Tip**: Try lowering **Confidence Threshold** (e.g. `0.08`–`0.12`), "
            f"enabling **SAHI Sliced Inference**, or using **{ENSEMBLE_CHOICE}**."
        )

    counts = collections.Counter(item["label"] for item in detected_items)
    src_counts = collections.Counter(item["source"] for item in detected_items)
    breakdown = "\n".join(f"- **{label}**: {count} item(s)" for label, count in counts.most_common())
    sources_md = " | ".join(f"**{src}**: {cnt}" for src, cnt in src_counts.most_common())

    summary_md = (
        f"### Found **{len(detected_items)}** trash object(s) using {mode}{timing}\n\n"
        f"**Model contributions:** {sources_md}\n\n"
        f"#### Category Breakdown:\n"
        f"{breakdown}\n\n"
        f"| # | Detected Class | Confidence | Model Source |\n"
        f"|---|---|---|---|\n"
    )
    max_rows = 100
    for idx, item in enumerate(detected_items[:max_rows], 1):
        summary_md += f"| {idx} | `{item['label']}` | **{item['conf']*100:.1f}%** | {item['source']} |\n"
    if len(detected_items) > max_rows:
        summary_md += f"\n*Showing top {max_rows} of {len(detected_items)} detections (sorted by confidence).*\n"
    return summary_md
