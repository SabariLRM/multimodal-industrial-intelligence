"""Step 10.1: Evaluate YOLO PPE object detector on the held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings, resolve_device
from src.vision.ppe_detector import verify_model_ppe_support
from src.vision.train_yolo import evaluate_yolo_on_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO PPE object detector.")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Evaluation split")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size")
    args = parser.parse_args()

    settings = load_settings()
    device = resolve_device(settings.device)
    weights_path = settings.resolve_path(settings.vision.finetuned_weights)
    data_yaml = settings.resolve_path(settings.paths.datasets_dir) / "construction-ppe-prepared" / "data.yaml"
    out_json = settings.resolve_path(settings.paths.eval_results_dir) / "yolo_test_metrics.json"

    baseline_audit = verify_model_ppe_support(
        settings.vision.base_model, expected_classes=settings.vision.target_classes
    )
    finetuned_audit = verify_model_ppe_support(
        weights_path, expected_classes=settings.vision.target_classes
    )
    metrics = evaluate_yolo_on_split(
        weights_path=weights_path,
        data_yaml=data_yaml,
        split=args.split,
        imgsz=args.imgsz,
        device=device,
        output_json=None,
    )
    metrics["baseline_coco_audit"] = {
        "weights": baseline_audit["weights"],
        "supports_core_ppe": baseline_audit["supports_core_ppe"],
        "supported_target_classes": baseline_audit["supported_target_classes"],
        "missing_target_classes": baseline_audit["missing_target_classes"],
    }
    metrics["finetuned_ppe_audit"] = {
        "weights": finetuned_audit["weights"],
        "supports_core_ppe": finetuned_audit["supports_core_ppe"],
        "supported_target_classes": finetuned_audit["supported_target_classes"],
        "missing_target_classes": finetuned_audit["missing_target_classes"],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
