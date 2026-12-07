"""YOLO PPE fine-tuning, baseline COCO class verification, and test evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.config import AppSettings, load_settings, resolve_device
from src.utils.exceptions import DetectionError
from src.utils.logger import get_logger
from src.vision.ppe_detector import verify_model_ppe_support

logger = get_logger("safety_copilot.train_yolo")


def run_baseline_class_audit(settings: AppSettings) -> dict[str, Any]:
    """Verify and record which PPE classes exist in the un-finetuned COCO YOLO checkpoint."""
    models_dir = settings.resolve_path(settings.paths.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    audit = verify_model_ppe_support(
        settings.vision.base_model,
        expected_classes=settings.vision.target_classes or None,
    )
    out_path = models_dir / "pretrained_class_audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def train_ppe_yolo(
    data_yaml: Path | None = None,
    epochs: int = 15,
    batch: int = 16,
    imgsz: int = 640,
    settings: AppSettings | None = None,
) -> dict[str, Any]:
    """Fine-tune YOLO on the prepared PPE dataset and evaluate on the held-out test split."""
    cfg = settings or load_settings()
    device = resolve_device(cfg.device)
    datasets_dir = cfg.resolve_path(cfg.paths.datasets_dir)
    models_dir = cfg.resolve_path(cfg.paths.models_dir)
    eval_dir = cfg.resolve_path(cfg.paths.eval_results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    resolved_yaml = data_yaml or (datasets_dir / "construction-ppe-prepared" / "data.yaml")
    if not resolved_yaml.exists():
        raise DetectionError(
            f"Prepared dataset YAML not found at {resolved_yaml}. "
            "Run `python -m src.vision.dataset_prep` first."
        )

    baseline_audit = run_baseline_class_audit(cfg)
    logger.info(
        "Starting YOLO fine-tuning (%s -> %s) for %d epochs on device=%s",
        cfg.vision.base_model,
        resolved_yaml,
        epochs,
        device,
    )

    model = YOLO(cfg.vision.base_model)
    train_project = models_dir / "yolo_runs"
    results = model.train(
        data=str(resolved_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(train_project),
        name="ppe_yolo11n",
        exist_ok=True,
        patience=8,
        seed=42,
        plots=True,
        verbose=True,
    )

    best_candidate = Path(results.save_dir) / "weights" / "best.pt"
    if not best_candidate.exists():
        best_candidate = Path(results.save_dir) / "weights" / "last.pt"
    if not best_candidate.exists():
        raise DetectionError(f"No trained checkpoint found under {results.save_dir}")

    dest_weights = cfg.resolve_path(cfg.vision.finetuned_weights)
    dest_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_candidate, dest_weights)
    logger.info("Saved best fine-tuned weights to %s", dest_weights)

    finetuned_audit = verify_model_ppe_support(
        dest_weights, expected_classes=cfg.vision.target_classes or None
    )

    eval_metrics = evaluate_yolo_on_split(
        weights_path=dest_weights,
        data_yaml=resolved_yaml,
        split="test",
        imgsz=imgsz,
        device=device,
        output_json=eval_dir / "yolo_test_metrics.json",
    )

    return {
        "baseline_class_audit": baseline_audit,
        "finetuned_class_audit": finetuned_audit,
        "best_weights": str(dest_weights),
        "test_evaluation": eval_metrics,
    }


def evaluate_yolo_on_split(
    weights_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    device: str = "cpu",
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a YOLO detector on val or test split and compute Precision, Recall, mAP."""
    if not weights_path.exists():
        raise DetectionError(f"YOLO checkpoint not found: {weights_path}")
    if not data_yaml.exists():
        raise DetectionError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        device=device,
        plots=True,
        verbose=False,
    )

    box = val_res.box
    per_class: dict[str, dict[str, float]] = {}
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
        for i, cls_idx in enumerate(box.ap_class_index):
            cls_name = str(names.get(int(cls_idx), cls_idx))
            per_class[cls_name] = {
                "precision": round(float(box.p[i]), 4) if i < len(box.p) else 0.0,
                "recall": round(float(box.r[i]), 4) if i < len(box.r) else 0.0,
                "map50": round(float(box.ap50[i]), 4) if i < len(box.ap50) else 0.0,
                "map50_95": round(float(box.ap[i]), 4) if i < len(box.ap) else 0.0,
            }

    metrics = {
        "weights": str(weights_path),
        "data_yaml": str(data_yaml),
        "split": split,
        "overall": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "per_class": per_class,
        "speed_ms": {k: round(float(v), 2) for k, v in (val_res.speed or {}).items()},
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        logger.info("Saved YOLO %s metrics to %s", split, output_json)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate YOLO PPE detector.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of fine-tuning epochs")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    args = parser.parse_args()

    summary = train_ppe_yolo(epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
