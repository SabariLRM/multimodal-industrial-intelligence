"""YOLO-based PPE object detector with programmatic class verification and media inference."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.config import AppSettings, load_settings, resolve_device
from src.schemas import (
    BoundingBox,
    Detection,
    MediaAnalysisResult,
    PPEComplianceSummary,
)
from src.utils.exceptions import DetectionError
from src.utils.logger import get_logger
from src.vision.media_processor import (
    detect_media_type,
    draw_detections,
    extract_video_frames,
    inspect_media_metadata,
    load_image,
    write_annotated_video,
)

logger = get_logger("safety_copilot.ppe_detector")

REQUIRED_CORE_PPE = {"person", "helmet", "vest"}


def verify_model_ppe_support(
    weights: str | Path,
    expected_classes: list[str] | None = None,
) -> dict[str, Any]:
    """Load a YOLO checkpoint and verify which PPE and safety classes exist in model.names."""
    expected = set(expected_classes or ["person", "helmet", "vest", "no-helmet", "no-vest"])
    try:
        model = YOLO(str(weights))
    except Exception as exc:
        raise DetectionError(f"Failed to load YOLO weights {weights!r}: {exc}") from exc

    raw_names = model.names
    if isinstance(raw_names, dict):
        class_names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        class_names = {idx: str(v) for idx, v in enumerate(raw_names)}

    present_set = {name.lower() for name in class_names.values()}
    supported = sorted(c for c in expected if c.lower() in present_set)
    missing = sorted(c for c in expected if c.lower() not in present_set)

    report = {
        "weights": str(weights),
        "num_classes": len(class_names),
        "class_names": class_names,
        "supported_target_classes": supported,
        "missing_target_classes": missing,
        "supports_core_ppe": REQUIRED_CORE_PPE.issubset(present_set),
    }
    logger.info(
        "Verified YOLO weights %s: %d classes, supports_core_ppe=%s, missing=%s",
        weights,
        len(class_names),
        report["supports_core_ppe"],
        missing,
    )
    return report


def _classify_detection_label(
    label: str,
    positive_ppe: set[str],
    concern_ppe: set[str],
) -> str:
    """Map raw YOLO class label to semantic safety category."""
    low = label.lower()
    if low == "person":
        return "person"
    if low in concern_ppe or low.startswith("no-"):
        return "ppe_missing"
    if low in positive_ppe:
        return "ppe_present"
    if low in {"forklift", "machinery", "excavator", "crane"}:
        return "equipment"
    return "other"


def summarize_ppe_compliance(
    detections: list[Detection],
    positive_ppe: set[str],
    concern_ppe: set[str],
) -> PPEComplianceSummary:
    """Aggregate frame/image detections into an advisory PPE compliance summary."""
    workers = 0
    ppe_present: Counter[str] = Counter()
    ppe_missing: Counter[str] = Counter()
    equipment: Counter[str] = Counter()

    for det in detections:
        cat = det.category
        if cat == "person":
            workers += 1
        elif cat == "ppe_present" or det.label.lower() in positive_ppe:
            ppe_present[det.label] += 1
        elif cat == "ppe_missing" or det.label.lower() in concern_ppe:
            ppe_missing[det.label] += 1
        elif cat == "equipment":
            equipment[det.label] += 1

    notes: list[str] = []
    if workers == 0:
        notes.append("No workers ('person') detected above confidence threshold.")
    else:
        notes.append(f"Detected {workers} worker bounding box instance(s) across sampled frame(s).")
        if "helmet" not in {k.lower() for k in ppe_present} and workers > 0:
            notes.append(
                "No 'helmet' detections recorded alongside workers; human inspector should verify head protection."
            )
        if "vest" not in {k.lower() for k in ppe_present} and workers > 0:
            notes.append(
                "No 'vest' detections recorded alongside workers; human inspector should verify high-visibility apparel."
            )

    if ppe_missing:
        missing_str = ", ".join(f"{k} (n={v})" for k, v in sorted(ppe_missing.items()))
        notes.append(
            f"Candidate missing-PPE detections flagged: {missing_str}. "
            "Treat as advisory predictions requiring human confirmation."
        )
    if equipment:
        eq_str = ", ".join(f"{k} (n={v})" for k, v in sorted(equipment.items()))
        notes.append(f"Industrial equipment detected: {eq_str}. Check pedestrian separation zones.")

    return PPEComplianceSummary(
        workers_detected=workers,
        ppe_items_detected=dict(sorted(ppe_present.items())),
        missing_ppe_candidates=dict(sorted(ppe_missing.items())),
        equipment_detected=dict(sorted(equipment.items())),
        requires_human_verification=True,
        advisory_notes=notes,
    )


class PPEDetector:
    """YOLO-based PPE object detector supporting images and OpenCV video frame streams."""

    def __init__(
        self,
        weights_path: Path | str | None = None,
        settings: AppSettings | None = None,
        require_ppe_classes: bool = False,
    ) -> None:
        self.settings = settings or load_settings()
        self.device = resolve_device(self.settings.device)
        configured_weights = (
            Path(weights_path)
            if weights_path is not None
            else self.settings.resolve_path(self.settings.vision.finetuned_weights)
        )
        if configured_weights.exists():
            self.weights_path = str(configured_weights)
        else:
            if require_ppe_classes:
                raise DetectionError(
                    f"Fine-tuned PPE weights not found at {configured_weights}. "
                    "Run `python -m src.vision.train_yolo` first."
                )
            logger.warning(
                "Fine-tuned weights not found at %s; falling back to base model %s",
                configured_weights,
                self.settings.vision.base_model,
            )
            self.weights_path = self.settings.vision.base_model

        self.class_audit = verify_model_ppe_support(
            self.weights_path, expected_classes=self.settings.vision.target_classes or None
        )
        if require_ppe_classes and not self.class_audit["supports_core_ppe"]:
            raise DetectionError(
                f"Model {self.weights_path} lacks required PPE classes: "
                f"{self.class_audit['missing_target_classes']}"
            )

        self.model = YOLO(self.weights_path)
        self.positive_ppe = {c.lower() for c in self.settings.vision.ppe_positive_classes} or {
            "helmet",
            "vest",
            "gloves",
            "boots",
            "glasses",
            "mask",
            "ear-protection",
        }
        self.concern_ppe = {c.lower() for c in self.settings.vision.ppe_concern_classes} or {
            "no-helmet",
            "no-vest",
            "no-gloves",
        }

    def _infer_frame(
        self,
        frame_bgr: Any,
        conf: float,
        iou: float,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> list[Detection]:
        """Run YOLO prediction on a single BGR image array."""
        try:
            results = self.model.predict(
                source=frame_bgr,
                conf=conf,
                iou=iou,
                imgsz=self.settings.vision.image_size,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise DetectionError(f"YOLO inference failed on frame {frame_index}: {exc}") from exc

        detections: list[Detection] = []
        if not results:
            return detections

        res = results[0]
        if res.boxes is None:
            return detections

        names = res.names if isinstance(res.names, dict) else self.class_audit["class_names"]
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            label = str(names.get(cls_id, f"class_{cls_id}"))
            category = _classify_detection_label(label, self.positive_ppe, self.concern_ppe)
            detections.append(
                Detection(
                    label=label,
                    confidence=round(score, 4),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    category=category,  # type: ignore[arg-type]
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                )
            )
        return detections

    def predict_image(
        self,
        image_path: Path | str,
        output_path: Path | str | None = None,
        conf: float | None = None,
        iou: float | None = None,
    ) -> MediaAnalysisResult:
        """Analyze a single industrial image and save annotated visualization."""
        start = time.perf_counter()
        img_path = Path(image_path)
        meta = inspect_media_metadata(img_path)
        if meta["media_type"] != "image":
            raise DetectionError(f"Expected image path, got video: {img_path}")

        image_bgr = load_image(img_path)
        conf_val = self.settings.vision.confidence_threshold if conf is None else conf
        iou_val = self.settings.vision.iou_threshold if iou is None else iou

        detections = self._infer_frame(image_bgr, conf=conf_val, iou=iou_val)
        annotated = draw_detections(image_bgr, detections)

        if output_path is None:
            out_dir = self.settings.resolve_path(self.settings.paths.outputs_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{img_path.stem}_annotated.jpg"
        else:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

        import cv2

        cv2.imwrite(str(out_file), annotated)
        summary = summarize_ppe_compliance(detections, self.positive_ppe, self.concern_ppe)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return MediaAnalysisResult(
            media_path=str(img_path),
            media_type="image",
            width=meta["width"],
            height=meta["height"],
            fps=0.0,
            frame_count=1,
            sampled_frames=1,
            extracted_frame_paths=[str(img_path)],
            annotated_media_path=str(out_file),
            detections=detections,
            compliance_summary=summary,
            model_name=Path(self.weights_path).name,
            latency_ms=round(elapsed_ms, 2),
        )

    def predict_video(
        self,
        video_path: Path | str,
        output_dir: Path | str | None = None,
        sample_fps: float | None = None,
        max_frames: int | None = None,
        conf: float | None = None,
        iou: float | None = None,
    ) -> MediaAnalysisResult:
        """Sample frames from a video, detect PPE per frame, and write an annotated MP4."""
        start = time.perf_counter()
        vid_path = Path(video_path)
        meta = inspect_media_metadata(vid_path)
        if meta["media_type"] != "video":
            raise DetectionError(f"Expected video path, got image: {vid_path}")

        base_out = (
            Path(output_dir)
            if output_dir is not None
            else self.settings.resolve_path(self.settings.paths.outputs_dir) / vid_path.stem
        )
        frames_dir = base_out / "frames"
        annotated_frames_dir = base_out / "annotated_frames"
        annotated_frames_dir.mkdir(parents=True, exist_ok=True)

        s_fps = self.settings.vision.video_sample_fps if sample_fps is None else sample_fps
        m_frames = self.settings.vision.max_video_frames if max_frames is None else max_frames
        conf_val = self.settings.vision.confidence_threshold if conf is None else conf
        iou_val = self.settings.vision.iou_threshold if iou is None else iou

        sampled = extract_video_frames(vid_path, frames_dir, sample_fps=s_fps, max_frames=m_frames)

        import cv2

        all_detections: list[Detection] = []
        annotated_arrays = []
        extracted_paths: list[str] = []

        for item in sampled:
            fpath = Path(item["frame_path"])
            extracted_paths.append(str(fpath))
            frame_bgr = load_image(fpath)
            frame_dets = self._infer_frame(
                frame_bgr,
                conf=conf_val,
                iou=iou_val,
                frame_index=item["frame_index"],
                timestamp_sec=item["timestamp_sec"],
            )
            all_detections.extend(frame_dets)
            annotated = draw_detections(frame_bgr, frame_dets)
            annotated_arrays.append(annotated)
            cv2.imwrite(str(annotated_frames_dir / fpath.name), annotated)

        annotated_video_path = write_annotated_video(
            annotated_arrays, base_out / f"{vid_path.stem}_annotated.mp4", fps=max(1.0, s_fps)
        )
        summary = summarize_ppe_compliance(all_detections, self.positive_ppe, self.concern_ppe)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return MediaAnalysisResult(
            media_path=str(vid_path),
            media_type="video",
            width=meta["width"],
            height=meta["height"],
            fps=meta["fps"],
            frame_count=meta["frame_count"],
            sampled_frames=len(sampled),
            extracted_frame_paths=extracted_paths,
            annotated_media_path=str(annotated_video_path),
            detections=all_detections,
            compliance_summary=summary,
            model_name=Path(self.weights_path).name,
            latency_ms=round(elapsed_ms, 2),
        )

    def predict_media(
        self,
        media_path: Path | str,
        conf: float | None = None,
        iou: float | None = None,
    ) -> MediaAnalysisResult:
        """Automatically dispatch image or video PPE inspection."""
        path = Path(media_path)
        mtype = detect_media_type(path)
        if mtype == "image":
            return self.predict_image(path, conf=conf, iou=iou)
        return self.predict_video(path, conf=conf, iou=iou)
