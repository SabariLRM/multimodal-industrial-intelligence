"""OpenCV image and video processing pipeline for industrial safety inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.schemas import Detection
from src.utils.exceptions import MediaProcessingError
from src.utils.logger import get_logger

logger = get_logger("safety_copilot.media_processor")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

CATEGORY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "ppe_present": (46, 175, 80),    # Green
    "ppe_missing": (48, 59, 235),    # Red
    "person": (235, 145, 45),        # Blue
    "equipment": (0, 180, 245),      # Amber
    "other": (180, 180, 180),        # Gray
}


def detect_media_type(media_path: Path) -> str:
    """Classify a media file path as 'image' or 'video' by extension."""
    suffix = media_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise MediaProcessingError(
        f"Unsupported media format {suffix!r} for {media_path}. "
        f"Supported images={sorted(IMAGE_EXTENSIONS)}, videos={sorted(VIDEO_EXTENSIONS)}"
    )


def load_image(image_path: Path) -> np.ndarray:
    """Read an image from disk as a BGR NumPy array with validation."""
    if not image_path.exists():
        raise MediaProcessingError(f"Image file not found: {image_path}")
    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        raise MediaProcessingError(f"Failed to decode image file: {image_path}")
    return image


def resize_aspect_preserving(image: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    """Downscale an image while preserving aspect ratio if larger than max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image
    scale = max_dim / float(largest)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def inspect_media_metadata(media_path: Path) -> dict[str, Any]:
    """Return dimensions, FPS, frame count, and duration metadata for an image or video."""
    if not media_path.exists():
        raise MediaProcessingError(f"Media file not found: {media_path}")
    media_type = detect_media_type(media_path)

    if media_type == "image":
        img = load_image(media_path)
        h, w = img.shape[:2]
        return {
            "media_path": str(media_path),
            "media_type": "image",
            "width": int(w),
            "height": int(h),
            "fps": 0.0,
            "frame_count": 1,
            "duration_sec": 0.0,
        }

    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        raise MediaProcessingError(f"Unable to open video stream: {media_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise MediaProcessingError(f"Invalid video dimensions ({width}x{height}) in {media_path}")

    return {
        "media_path": str(media_path),
        "media_type": "video",
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 2),
    }


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    sample_fps: float = 1.0,
    max_frames: int = 16,
) -> list[dict[str, Any]]:
    """Sample representative keyframes from an industrial video using OpenCV."""
    if not video_path.exists():
        raise MediaProcessingError(f"Video file not found: {video_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaProcessingError(f"Unable to open video file: {video_path}")

    extracted: list[dict[str, Any]] = []
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if native_fps <= 0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        step = max(1, int(round(native_fps / max(sample_fps, 0.1))))
        if total_frames > 0 and (total_frames // step) > max_frames:
            step = max(1, total_frames // max_frames)

        frame_idx = 0
        saved_idx = 0
        while saved_idx < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step == 0:
                timestamp_sec = round(frame_idx / native_fps, 2)
                frame_file = output_dir / f"{video_path.stem}_frame_{saved_idx:03d}.jpg"
                cv2.imwrite(str(frame_file), frame)
                extracted.append(
                    {
                        "frame_index": frame_idx,
                        "sample_index": saved_idx,
                        "timestamp_sec": timestamp_sec,
                        "frame_path": str(frame_file),
                    }
                )
                saved_idx += 1
            frame_idx += 1
    finally:
        cap.release()

    if not extracted:
        raise MediaProcessingError(f"No frames could be extracted from video: {video_path}")

    logger.info("Extracted %d frames from %s", len(extracted), video_path.name)
    return extracted


def draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    show_advisory_banner: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, labels, confidence scores, and advisory watermark on an image."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 320)))
    font_scale = max(0.45, min(0.85, min(h, w) / 900.0))

    for det in detections:
        x1 = max(0, min(w - 1, int(round(det.bbox.x1))))
        y1 = max(0, min(h - 1, int(round(det.bbox.y1))))
        x2 = max(0, min(w - 1, int(round(det.bbox.x2))))
        y2 = max(0, min(h - 1, int(round(det.bbox.y2))))
        color = CATEGORY_COLORS_BGR.get(det.category, (200, 200, 200))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        text = f"{det.label} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        label_y1 = max(0, y1 - th - baseline - 6)
        label_y2 = max(th + baseline + 6, y1)
        cv2.rectangle(canvas, (x1, label_y1), (min(w - 1, x1 + tw + 8), label_y2), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + 4, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if show_advisory_banner:
        banner_h = 28
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (20, 20, 20), -1)
        canvas = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0)
        cv2.putText(
            canvas,
            "AI Prediction (Advisory) - Requires Human Safety Inspector Verification",
            (10, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    return canvas


def write_annotated_video(
    annotated_frames: list[np.ndarray],
    output_path: Path,
    fps: float = 2.0,
) -> Path:
    """Encode annotated BGR frames into an MP4 video file."""
    if not annotated_frames:
        raise MediaProcessingError("Cannot encode empty annotated_frames list.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = annotated_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, max(0.5, fps), (w, h))
    if not writer.isOpened():
        raise MediaProcessingError(f"Failed to initialize VideoWriter at {output_path}")
    try:
        for frame in annotated_frames:
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
    finally:
        writer.release()
    return output_path
