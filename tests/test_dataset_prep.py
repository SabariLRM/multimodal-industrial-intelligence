"""Unit tests for PPE dataset validation, splitting, and EDA generation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from src.vision.dataset_prep import generate_eda_visualizations, prepare_yolo_splits


def test_prepare_yolo_splits_filters_invalid_and_creates_eda(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_ppe"
    for split, count in [("train", 8), ("val", 4)]:
        img_dir = raw_dir / "images" / split
        lbl_dir = raw_dir / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for i in range(count):
            img_path = img_dir / f"sample_{split}_{i}.jpg"
            cv2.imwrite(str(img_path), np.full((200, 300, 3), 100, dtype=np.uint8))
            lbl_path = lbl_dir / f"sample_{split}_{i}.txt"
            lbl_path.write_text("0 0.5 0.25 0.2 0.2\n10 0.5 0.5 0.4 0.8\n", encoding="utf-8")

    # Add one corrupted/empty label sample and one out-of-bounds bbox sample to ensure filtering
    bad_img = raw_dir / "images" / "train" / "bad_sample.jpg"
    cv2.imwrite(str(bad_img), np.zeros((100, 100, 3), dtype=np.uint8))
    (raw_dir / "labels" / "train" / "bad_sample.txt").write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")

    prepared_dir = tmp_path / "prepared"
    manifest = prepare_yolo_splits(raw_dir, prepared_dir, seed=42, force=True)
    assert manifest["total_valid_images"] == 12
    assert manifest["warnings_count"] >= 1
    assert (prepared_dir / "data.yaml").exists()

    parsed_yaml = yaml.safe_load((prepared_dir / "data.yaml").read_text(encoding="utf-8"))
    assert parsed_yaml["names"][0] == "helmet"
    assert parsed_yaml["names"][10] == "person"

    eda_dir = tmp_path / "eda"
    plots = generate_eda_visualizations(prepared_dir, eda_dir)
    for path_str in plots.values():
        assert Path(path_str).exists()
