"""Video trash detection pipeline with live frame streaming, IoU tracking, and H.264 export."""

import collections
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from detector import (
    ENSEMBLE_CHOICE,
    PALETTE,
    TrashDetector,
    _box_area,
    _iou,
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTS


def _find_ffmpeg() -> Optional[str]:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _box_center(box: List[int]) -> Tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


class SimpleIoUTracker:
    """Lightweight multi-object tracker using IoU with center-distance fallback."""

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 3, max_dist_ratio: float = 0.08):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.max_dist_ratio = max_dist_ratio
        self.next_id = 1
        self.tracks: Dict[int, dict] = {}
        self.unique_objects: Dict[int, dict] = {}

    def update(self, detections: List[dict], frame_idx: int, frame_w: int, frame_h: int) -> List[dict]:
        """Assign persistent `track_id` values to detections for the current frame."""
        diag = math.hypot(frame_w, frame_h)
        max_dist = max(24.0, diag * self.max_dist_ratio)

        # Build candidate (score, track_id, det_idx) matches
        pairs = []
        for tid, tr in self.tracks.items():
            t_box = tr["box"]
            tcx, tcy = _box_center(t_box)
            for di, det in enumerate(detections):
                d_box = det["box"]
                iou_val = _iou(t_box, d_box)
                if iou_val >= self.iou_threshold:
                    score = 1.0 + iou_val
                    pairs.append((score, tid, di))
                else:
                    dcx, dcy = _box_center(d_box)
                    dist = math.hypot(dcx - tcx, dcy - tcy)
                    if dist <= max_dist:
                        # Only fall back to centroid distance when sizes are reasonably similar
                        ta = max(1.0, _box_area(t_box))
                        da = max(1.0, _box_area(d_box))
                        ratio = min(ta, da) / max(ta, da)
                        if ratio >= 0.35:
                            score = 0.5 * (1.0 - dist / max_dist) + 0.5 * ratio
                            pairs.append((score, tid, di))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matched_tracks = set()
        matched_dets = set()
        tracked: List[dict] = [None] * len(detections)  # type: ignore[list-item]

        for _, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            det = dict(detections[di])
            det["track_id"] = tid
            tracked[di] = det

            tr = self.tracks[tid]
            tr["box"] = det["box"]
            tr["label"] = det["label"]
            tr["conf"] = det["conf"]
            tr["source"] = det["source"]
            tr["color"] = det["color"]
            tr["missed"] = 0
            tr["hits"] += 1

            u = self.unique_objects[tid]
            u["last_frame"] = frame_idx
            u["hits"] += 1
            if det["conf"] > u["best_conf"]:
                u["best_conf"] = det["conf"]
                u["label"] = det["label"]
                u["source"] = det["source"]

        # Create new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            item = dict(det)
            item["track_id"] = tid
            tracked[di] = item

            self.tracks[tid] = {
                "box": item["box"],
                "label": item["label"],
                "conf": item["conf"],
                "source": item["source"],
                "color": item["color"],
                "missed": 0,
                "hits": 1,
            }
            self.unique_objects[tid] = {
                "track_id": tid,
                "label": item["label"],
                "best_conf": item["conf"],
                "source": item["source"],
                "first_frame": frame_idx,
                "last_frame": frame_idx,
                "hits": 1,
            }

        # Age unmatched tracks
        stale = []
        for tid, tr in self.tracks.items():
            if tid not in matched_tracks:
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        return tracked

    def reset_active_tracks(self):
        """Clear active tracks on a hard scene cut while keeping unique object totals."""
        self.tracks.clear()


def encode_h264_mp4(raw_path: Path, out_path: Path) -> Path:
    """Re-encode raw OpenCV MP4 into browser-playable H.264 (yuv420p + faststart)."""
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        if raw_path != out_path:
            shutil.copy(raw_path, out_path)
        return out_path

    cmd = [
        ffmpeg,
        "-y",
        "-i", str(raw_path),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags", "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        shutil.copy(raw_path, out_path)
    return out_path


def draw_video_frame(
    frame_rgb: np.ndarray,
    boxes_data: List[dict],
    frame_idx: int,
    total_frames: int,
    timestamp_s: float,
    unique_count: Optional[int],
    is_detected_frame: bool,
    show_track_ids: bool,
    mode_label: str,
) -> np.ndarray:
    """Render bounding boxes, track IDs, and a live detection HUD onto a video frame."""
    h, w = frame_rgb.shape[:2]
    vis_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    # Scale visual weights nicely for 480p / 720p / 1080p+ frames
    scale = max(0.75, min(1.5, max(w, h) / 960.0))
    dense = len(boxes_data) >= 25
    font_scale = (0.34 if dense else 0.42) * scale
    thickness = 1 if dense else max(1, int(round(1.6 * scale)))

    for item in boxes_data:
        x1, y1, x2, y2 = [int(round(v)) for v in item["box"]]
        color = item.get("color") or PALETTE[item["cls_id"] % len(PALETTE)]
        if show_track_ids and "track_id" in item:
            label = f"#{item['track_id']} {item['label']} {item['conf']:.2f}"
        else:
            label = f"{item['label']} {item['conf']:.2f}"

        cv2.rectangle(vis_bgr, (x1, y1), (x2, y2), color, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        bg_y1 = max(y1 - th - 5, 0)
        bg_y2 = max(bg_y1 + th + 5, y1)
        cv2.rectangle(vis_bgr, (x1, bg_y1), (min(x1 + tw + 4, w), bg_y2), color, -1)
        cv2.putText(
            vis_bgr,
            label,
            (x1 + 2, min(bg_y2 - 3, h - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    # Translucent top-left HUD bar
    hud_parts = [
        f"Frame {frame_idx + 1}/{total_frames} ({timestamp_s:.1f}s)",
        f"Trash: {len(boxes_data)}",
    ]
    if unique_count is not None:
        hud_parts.append(f"Unique: {unique_count}")
    hud_parts.append(mode_label)
    hud_text = "  |  ".join(hud_parts)

    hud_font = 0.52 * scale
    (htw, hth), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, hud_font, 1)
    pad_x, pad_y = int(10 * scale), int(8 * scale)
    dot_r = max(4, int(5 * scale))
    bar_w = min(w - 16, htw + pad_x * 2 + dot_r * 3 + 6)
    bar_h = hth + pad_y * 2

    overlay = vis_bgr.copy()
    cv2.rectangle(overlay, (8, 8), (8 + bar_w, 8 + bar_h), (18, 22, 28), -1)
    vis_bgr = cv2.addWeighted(overlay, 0.72, vis_bgr, 0.28, 0)

    dot_color = (0, 230, 80) if is_detected_frame else (0, 195, 255)
    cv2.circle(vis_bgr, (8 + pad_x + dot_r, 8 + bar_h // 2), dot_r, dot_color, -1)
    cv2.putText(
        vis_bgr,
        hud_text,
        (8 + pad_x + dot_r * 3 + 2, 8 + bar_h - pad_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        hud_font,
        (245, 248, 252),
        1,
        cv2.LINE_AA,
    )

    return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)


def format_video_summary(
    status: str,
    frames_done: int,
    total_frames: int,
    sampled_done: int,
    sampled_total: int,
    elapsed_s: float,
    video_fps: float,
    unique_objects: Optional[Dict[int, dict]],
    per_frame_counts: List[int],
    class_counter: collections.Counter,
    source_counter: collections.Counter,
    use_sahi: bool,
    slice_size: int,
    model_choice: str,
    done: bool = False,
) -> str:
    """Build live progress / final markdown summary for video detection."""
    mode = f"SAHI ({slice_size}px tiles)" if use_sahi else "Standard YOLO"
    pct = (frames_done / max(1, total_frames)) * 100.0
    avg_det = (sum(per_frame_counts) / len(per_frame_counts)) if per_frame_counts else 0.0
    peak_det = max(per_frame_counts) if per_frame_counts else 0

    if not done:
        rate = sampled_done / max(0.01, elapsed_s)
        eta = (sampled_total - sampled_done) / rate if rate > 0 else 0.0
        header = f"### {status} — **{pct:.0f}%** (detected **{sampled_done}/{sampled_total}** sampled frames, ETA ~**{eta:.0f}s**)"
    else:
        header = f"### Finished! Processed **{total_frames}** frames (**{sampled_done}** analyzed) in **{elapsed_s:.1f}s**"

    lines = [
        header,
        f"**Model:** {model_choice} | **Mode:** {mode} | **Video FPS:** {video_fps:.1f}",
        "",
    ]

    if unique_objects is not None:
        unique_classes = collections.Counter(u["label"] for u in unique_objects.values())
        unique_sources = collections.Counter(u["source"] for u in unique_objects.values())
        lines.append(
            f"- **Unique trash objects tracked:** **{len(unique_objects)}**\n"
            f"- **Detections per analyzed frame:** avg **{avg_det:.1f}** | peak **{peak_det}**"
        )
        if unique_sources:
            src_md = " | ".join(f"**{s}**: {c}" for s, c in unique_sources.most_common())
            lines.append(f"- **Model contributions (unique tracks):** {src_md}")
        if unique_classes:
            lines.append("\n#### Unique Object Category Breakdown:")
            for label, count in unique_classes.most_common(20):
                lines.append(f"- **{label}**: {count} unique object(s)")
    else:
        lines.append(
            f"- **Total frame-level detections:** **{sum(per_frame_counts)}**\n"
            f"- **Detections per analyzed frame:** avg **{avg_det:.1f}** | peak **{peak_det}**"
        )
        if source_counter:
            src_md = " | ".join(f"**{s}**: {c}" for s, c in source_counter.most_common())
            lines.append(f"- **Model contributions:** {src_md}")
        if class_counter:
            lines.append("\n#### Category Breakdown (across analyzed frames):")
            for label, count in class_counter.most_common(20):
                lines.append(f"- **{label}**: {count}")

    return "\n".join(lines)


def process_video_stream(
    video_path: str,
    detector: TrashDetector,
    model_choice: str = ENSEMBLE_CHOICE,
    conf: float = 0.15,
    iou_thresh: float = 0.45,
    use_sahi: bool = True,
    slice_size: int = 384,
    overlap: float = 0.25,
    upscale_target: int = 1024,
    postprocess_type: str = "GREEDYNMM",
    filter_giant_boxes: bool = True,
    target_fps: float = 2.0,
    max_duration_s: float = 0.0,
    enable_tracking: bool = True,
    hold_boxes: bool = True,
    output_path: Optional[Path] = None,
) -> Generator[Tuple[Optional[np.ndarray], Optional[str], str, dict], None, None]:
    """Process a video frame-by-frame, yielding live previews and writing an H.264 MP4."""
    src = Path(video_path)
    if not src.exists():
        yield None, None, f"Video file not found: `{video_path}`", {}
        return

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        yield None, None, f"Could not open video: `{video_path}`", {}
        return

    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if video_fps <= 0.1 or math.isnan(video_fps):
        video_fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_duration_s and max_duration_s > 0:
        max_frames = max(1, int(round(max_duration_s * video_fps)))
        total_frames = min(raw_total_frames, max_frames) if raw_total_frames > 0 else max_frames
    else:
        total_frames = max(1, raw_total_frames)

    # Stride so we analyze ~target_fps frames per second
    stride = max(1, int(round(video_fps / max(0.25, float(target_fps)))))
    sampled_total = max(1, math.ceil(total_frames / stride))

    tmp_dir = Path(tempfile.mkdtemp(prefix="trash_video_"))
    raw_out_path = tmp_dir / "raw_annotated.mp4"
    final_out_path = Path(output_path) if output_path else (tmp_dir / f"{src.stem}_detected.mp4")
    final_out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_out_path), fourcc, video_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        yield None, None, "Could not initialize VideoWriter for output MP4.", {}
        return

    tracker = SimpleIoUTracker(iou_threshold=0.25, max_missed=max(2, int(round(target_fps * 1.5)))) if enable_tracking else None
    mode_label = f"SAHI {slice_size}px" if use_sahi else "YOLO"

    last_detections: List[dict] = []
    per_frame_counts: List[int] = []
    class_counter: collections.Counter = collections.Counter()
    source_counter: collections.Counter = collections.Counter()
    timeline: List[dict] = []

    t0 = time.time()
    frame_idx = 0
    sampled_done = 0
    prev_hist = None

    def _frame_hist(rgb: np.ndarray):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    try:
        while frame_idx < total_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            timestamp_s = frame_idx / video_fps
            curr_hist = _frame_hist(frame_rgb)
            is_cut = (
                prev_hist is not None
                and cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL) < 0.55
            )
            prev_hist = curr_hist
            if is_cut:
                last_detections = []
                if tracker is not None:
                    tracker.reset_active_tracks()

            should_detect = (frame_idx % stride == 0) or is_cut

            if should_detect:
                _, detections = detector.detect(
                    image_rgb=frame_rgb,
                    model_choice=model_choice,
                    conf=float(conf),
                    iou_thresh=float(iou_thresh),
                    show_masks=False,
                    use_sahi=bool(use_sahi),
                    slice_size=int(slice_size),
                    overlap=float(overlap),
                    upscale_target=int(upscale_target),
                    postprocess_type=postprocess_type,
                    filter_giant_boxes=bool(filter_giant_boxes),
                )
                if tracker is not None:
                    detections = tracker.update(detections, frame_idx=frame_idx, frame_w=width, frame_h=height)

                last_detections = detections
                sampled_done += 1
                per_frame_counts.append(len(detections))
                for d in detections:
                    class_counter[d["label"]] += 1
                    source_counter[d["source"]] += 1

                timeline.append({
                    "frame": frame_idx,
                    "timestamp_s": round(timestamp_s, 2),
                    "count": len(detections),
                    "classes": dict(collections.Counter(d["label"] for d in detections)),
                })

                annotated_rgb = draw_video_frame(
                    frame_rgb=frame_rgb,
                    boxes_data=detections,
                    frame_idx=frame_idx,
                    total_frames=total_frames,
                    timestamp_s=timestamp_s,
                    unique_count=len(tracker.unique_objects) if tracker is not None else None,
                    is_detected_frame=True,
                    show_track_ids=enable_tracking,
                    mode_label=mode_label,
                )
                writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

                status_md = format_video_summary(
                    status="Detecting live",
                    frames_done=frame_idx + 1,
                    total_frames=total_frames,
                    sampled_done=sampled_done,
                    sampled_total=sampled_total,
                    elapsed_s=time.time() - t0,
                    video_fps=video_fps,
                    unique_objects=tracker.unique_objects if tracker is not None else None,
                    per_frame_counts=per_frame_counts,
                    class_counter=class_counter,
                    source_counter=source_counter,
                    use_sahi=use_sahi,
                    slice_size=slice_size,
                    model_choice=model_choice,
                    done=False,
                )
                yield annotated_rgb, None, status_md, {}
            else:
                boxes_to_draw = last_detections if hold_boxes else []
                annotated_rgb = draw_video_frame(
                    frame_rgb=frame_rgb,
                    boxes_data=boxes_to_draw,
                    frame_idx=frame_idx,
                    total_frames=total_frames,
                    timestamp_s=timestamp_s,
                    unique_count=len(tracker.unique_objects) if tracker is not None else None,
                    is_detected_frame=False,
                    show_track_ids=enable_tracking,
                    mode_label=mode_label,
                )
                writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0:
        yield None, None, "No frames could be read from the uploaded video.", {}
        return

    encode_h264_mp4(raw_out_path, final_out_path)
    elapsed_total = time.time() - t0

    # Clean up raw intermediate mp4
    try:
        raw_out_path.unlink(missing_ok=True)
    except Exception:
        pass

    final_summary_md = format_video_summary(
        status="Finished",
        frames_done=frame_idx,
        total_frames=frame_idx,
        sampled_done=sampled_done,
        sampled_total=sampled_done,
        elapsed_s=elapsed_total,
        video_fps=video_fps,
        unique_objects=tracker.unique_objects if tracker is not None else None,
        per_frame_counts=per_frame_counts,
        class_counter=class_counter,
        source_counter=source_counter,
        use_sahi=use_sahi,
        slice_size=slice_size,
        model_choice=model_choice,
        done=True,
    )

    summary_dict = {
        "video": src.name,
        "output_video": str(final_out_path),
        "width": width,
        "height": height,
        "fps": round(video_fps, 2),
        "total_frames": frame_idx,
        "analyzed_frames": sampled_done,
        "stride": stride,
        "elapsed_s": round(elapsed_total, 2),
        "model": model_choice,
        "use_sahi": use_sahi,
        "slice_size": slice_size,
        "conf": conf,
        "avg_detections_per_frame": round(sum(per_frame_counts) / max(1, len(per_frame_counts)), 2),
        "peak_detections_in_frame": max(per_frame_counts) if per_frame_counts else 0,
        "unique_objects_count": len(tracker.unique_objects) if tracker is not None else None,
        "unique_class_counts": (
            dict(collections.Counter(u["label"] for u in tracker.unique_objects.values()))
            if tracker is not None
            else None
        ),
        "frame_class_counts": dict(class_counter),
        "source_counts": dict(source_counter),
        "timeline": timeline,
    }

    yield annotated_rgb, str(final_out_path), final_summary_md, summary_dict
