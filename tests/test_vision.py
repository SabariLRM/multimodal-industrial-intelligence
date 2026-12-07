"""Unit tests for OpenCV media processing, dataset validation, and PPE detection summary."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.schemas import BoundingBox, Detection
from src.utils.exceptions import MediaProcessingError
from src.vision.media_processor import (
    detect_media_type,
    draw_detections,
    extract_video_frames,
    inspect_media_metadata,
    load_image,
    resize_aspect_preserving,
    write_annotated_video,
)
from src.vision.ppe_detector import summarize_ppe_compliance


def test_detect_media_type_and_invalid_extension() -> None:
    assert detect_media_type(Path("site.jpg")) == "image"
    assert detect_media_type(Path("cctv.mp4")) == "video"
    with pytest.raises(MediaProcessingError):
        detect_media_type(Path("document.pdf"))


def test_image_load_resize_and_draw(tmp_path: Path) -> None:
    img_path = tmp_path / "factory.jpg"
    sample = np.full((800, 1600, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(img_path), sample)

    loaded = load_image(img_path)
    assert loaded.shape == (800, 1600, 3)

    resized = resize_aspect_preserving(loaded, max_dim=800)
    assert resized.shape == (400, 800, 3)

    dets = [
        Detection(
            label="person",
            confidence=0.92,
            bbox=BoundingBox(x1=50, y1=50, x2=200, y2=400),
            category="person",
        ),
        Detection(
            label="no-helmet",
            confidence=0.81,
            bbox=BoundingBox(x1=90, y1=55, x2=145, y2=110),
            category="ppe_missing",
        ),
    ]
    annotated = draw_detections(resized, dets)
    assert annotated.shape == resized.shape
    assert not np.array_equal(annotated, resized)


def test_video_frame_extraction_and_encoding(tmp_path: Path) -> None:
    vid_path = tmp_path / "line_cam.mp4"
    frames = [np.full((240, 320, 3), i * 25, dtype=np.uint8) for i in range(10)]
    write_annotated_video(frames, vid_path, fps=5.0)

    meta = inspect_media_metadata(vid_path)
    assert meta["media_type"] == "video"
    assert meta["width"] == 320
    assert meta["height"] == 240

    extracted = extract_video_frames(vid_path, tmp_path / "frames", sample_fps=2.5, max_frames=4)
    assert 1 <= len(extracted) <= 4
    assert Path(extracted[0]["frame_path"]).exists()


def test_ppe_compliance_summary_advisory_flags() -> None:
    dets = [
        Detection(label="person", confidence=0.9, bbox=BoundingBox(x1=0, y1=0, x2=50, y2=100), category="person"),
        Detection(label="helmet", confidence=0.85, bbox=BoundingBox(x1=10, y1=0, x2=40, y2=20), category="ppe_present"),
        Detection(label="no-vest", confidence=0.77, bbox=BoundingBox(x1=5, y1=25, x2=45, y2=70), category="ppe_missing"),
    ]
    summary = summarize_ppe_compliance(dets, {"helmet", "vest"}, {"no-helmet", "no-vest"})
    assert summary.workers_detected == 1
    assert summary.ppe_items_detected["helmet"] == 1
    assert summary.missing_ppe_candidates["no-vest"] == 1
    assert summary.requires_human_verification is True
