"""Dataset download, validation, deterministic splitting, and EDA visualization for PPE detection."""

from __future__ import annotations

import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import yaml

from src.config import AppSettings, load_settings
from src.utils.exceptions import DetectionError
from src.utils.logger import get_logger

logger = get_logger("safety_copilot.dataset_prep")

CONSTRUCTION_PPE_ZIP_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
)

CONSTRUCTION_PPE_CLASSES: dict[int, str] = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "ear-protection",
    5: "glasses",
    6: "mask",
    7: "no-helmet",
    8: "no-gloves",
    9: "no-vest",
    10: "person",
    11: "forklift",
}

DATASET_CATALOG: dict[str, dict[str, str]] = {
    "construction-ppe": {
        "name": "Ultralytics Construction-PPE",
        "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
        "format": "YOLO normalized bounding boxes (class cx cy w h)",
        "url": CONSTRUCTION_PPE_ZIP_URL,
        "notes": "Contains 12 safety-critical classes including person, helmet, vest, no-helmet, no-vest, gloves, boots, mask, glasses, ear-protection, forklift.",
    },
    "huggingface_ppe_detection": {
        "name": "Mirai7876/PPE_Detection (Hugging Face Hub)",
        "license": "Public community dataset (verify repo card before commercial use)",
        "format": "YOLO format (train/valid/test + data.yaml)",
        "url": "https://huggingface.co/datasets/Mirai7876/PPE_Detection",
        "notes": "Covers vest, safety shoe, mask, helmet, goggles, gloves.",
    },
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_construction_ppe(raw_dir: Path, force: bool = False, max_retries: int = 12) -> Path:
    """Download (with HTTP Range resume) and extract the Ultralytics Construction-PPE dataset."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "construction-ppe.zip"
    part_path = raw_dir / "construction-ppe.zip.part"
    extract_dir = raw_dir / "construction-ppe"

    if extract_dir.exists() and any(extract_dir.rglob("*.txt")) and not force:
        logger.info("Dataset already extracted at %s", extract_dir)
        return extract_dir

    if force:
        zip_path.unlink(missing_ok=True)
        part_path.unlink(missing_ok=True)

    # Salvage any interrupted earlier download into .part for Range resume
    if zip_path.exists() and not zipfile.is_zipfile(zip_path) and not part_path.exists():
        zip_path.rename(part_path)

    if not zip_path.exists():
        logger.info("Downloading Construction-PPE dataset from %s", CONSTRUCTION_PPE_ZIP_URL)
        expected_total: int | None = None
        for attempt in range(1, max_retries + 1):
            downloaded = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
            try:
                with requests.get(
                    CONSTRUCTION_PPE_ZIP_URL, headers=headers, stream=True, timeout=(30, 120)
                ) as resp:
                    if resp.status_code == 416 and part_path.exists():
                        break
                    resp.raise_for_status()
                    if resp.status_code == 206:
                        content_range = resp.headers.get("Content-Range", "")
                        if "/" in content_range:
                            expected_total = int(content_range.split("/")[-1])
                        mode = "ab"
                    else:
                        downloaded = 0
                        cl = resp.headers.get("Content-Length")
                        expected_total = int(cl) if cl and cl.isdigit() else None
                        mode = "wb"

                    with part_path.open(mode) as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                                downloaded += len(chunk)

                if expected_total is None or downloaded >= expected_total:
                    break
            except requests.RequestException as exc:
                logger.warning(
                    "Dataset download attempt %d/%d paused at %.1f MB (%s); resuming...",
                    attempt,
                    max_retries,
                    (part_path.stat().st_size if part_path.exists() else 0) / (1024 * 1024),
                    exc,
                )
                if attempt == max_retries:
                    raise DetectionError(f"Failed to download dataset after {max_retries} attempts: {exc}") from exc

        if not part_path.exists() or not zipfile.is_zipfile(part_path):
            raise DetectionError(f"Downloaded archive {part_path} is incomplete or corrupted.")
        part_path.rename(zip_path)

    logger.info("Extracting %s into %s", zip_path, extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    # Normalize nested folder if zip unpacks into construction-ppe/construction-ppe
    nested = extract_dir / "construction-ppe"
    if nested.is_dir() and (nested / "images").is_dir():
        for child in nested.iterdir():
            target = extract_dir / child.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(child), str(target))
        nested.rmdir()

    return extract_dir


def _find_image_label_pairs(dataset_root: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Collect valid (image_path, label_path) pairs and record malformed entries."""
    pairs: list[tuple[Path, Path]] = []
    warnings: list[str] = []

    image_files = sorted(
        p for p in dataset_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    for img_path in image_files:
        # Infer corresponding YOLO label path: images/<split>/<stem>.ext -> labels/<split>/<stem>.txt
        parts = list(img_path.parts)
        label_path: Path | None = None
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            lbl_parts = parts.copy()
            lbl_parts[idx] = "labels"
            candidate = Path(*lbl_parts).with_suffix(".txt")
            if candidate.exists():
                label_path = candidate

        if label_path is None:
            candidate = img_path.with_suffix(".txt")
            if candidate.exists():
                label_path = candidate

        if label_path is None:
            warnings.append(f"Missing label file for image: {img_path.name}")
            continue

        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            warnings.append(f"Unreadable image skipped: {img_path.name}")
            continue

        valid_lines: list[str] = []
        raw_lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in raw_lines:
            tokens = ln.split()
            if len(tokens) != 5:
                warnings.append(f"Malformed annotation line in {label_path.name}: {ln}")
                continue
            try:
                cls_id = int(tokens[0])
                cx, cy, w, h = map(float, tokens[1:])
            except ValueError:
                warnings.append(f"Non-numeric annotation in {label_path.name}: {ln}")
                continue

            if cls_id not in CONSTRUCTION_PPE_CLASSES:
                warnings.append(f"Unknown class {cls_id} in {label_path.name}")
                continue
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                warnings.append(f"Out-of-bounds normalized bbox in {label_path.name}: {ln}")
                continue
            valid_lines.append(ln)

        if not valid_lines:
            warnings.append(f"Empty valid annotations skipped: {label_path.name}")
            continue

        pairs.append((img_path, label_path))

    return pairs, warnings


def prepare_yolo_splits(
    raw_dataset_dir: Path,
    prepared_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.75,
    val_ratio: float = 0.125,
    test_ratio: float = 0.125,
    force: bool = False,
) -> dict[str, Any]:
    """Create deterministic, non-overlapping train/val/test splits and data.yaml."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    data_yaml_path = prepared_dir / "data.yaml"
    if data_yaml_path.exists() and not force:
        summary_file = prepared_dir / "split_manifest.json"
        if summary_file.exists():
            logger.info("Prepared splits already exist at %s", prepared_dir)
            return json.loads(summary_file.read_text(encoding="utf-8"))

    if prepared_dir.exists():
        shutil.rmtree(prepared_dir)

    pairs, warnings = _find_image_label_pairs(raw_dataset_dir)
    if not pairs:
        raise DetectionError(f"No valid image/label pairs found under {raw_dataset_dir}")

    # Preserve original train vs val separation where possible while carving out a clean test set.
    orig_train = [p for p in pairs if "/train/" in str(p[0]).replace("\\", "/")]
    orig_val = [p for p in pairs if "/val/" in str(p[0]).replace("\\", "/")]

    rng = random.Random(seed)
    if orig_train and orig_val and len(orig_val) >= 40:
        rng.shuffle(orig_val)
        half = len(orig_val) // 2
        splits = {
            "train": sorted(orig_train, key=lambda x: x[0].name),
            "val": sorted(orig_val[:half], key=lambda x: x[0].name),
            "test": sorted(orig_val[half:], key=lambda x: x[0].name),
        }
    else:
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        n_total = len(shuffled)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        splits = {
            "train": shuffled[:n_train],
            "val": shuffled[n_train : n_train + n_val],
            "test": shuffled[n_train + n_val :],
        }

    split_stats: dict[str, Any] = {}
    for split_name, split_pairs in splits.items():
        img_out_dir = prepared_dir / "images" / split_name
        lbl_out_dir = prepared_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        class_counts: Counter[str] = Counter()
        for idx, (src_img, src_lbl) in enumerate(split_pairs):
            dst_stem = f"{split_name}_{idx:04d}_{src_img.stem}"
            dst_img = img_out_dir / f"{dst_stem}{src_img.suffix.lower()}"
            dst_lbl = lbl_out_dir / f"{dst_stem}.txt"
            shutil.copy2(src_img, dst_img)

            # Copy only validated lines
            clean_lines: list[str] = []
            for ln in src_lbl.read_text(encoding="utf-8").splitlines():
                tokens = ln.strip().split()
                if len(tokens) != 5:
                    continue
                cls_id = int(tokens[0])
                cx, cy, w, h = map(float, tokens[1:])
                if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0:
                    clean_lines.append(ln.strip())
                    class_counts[CONSTRUCTION_PPE_CLASSES[cls_id]] += 1
            dst_lbl.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")

        split_stats[split_name] = {
            "num_images": len(split_pairs),
            "num_annotations": sum(class_counts.values()),
            "class_counts": dict(sorted(class_counts.items())),
        }

    yaml_payload = {
        "path": str(prepared_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CONSTRUCTION_PPE_CLASSES,
    }
    with data_yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(yaml_payload, fh, sort_keys=False)

    manifest = {
        "dataset_info": DATASET_CATALOG["construction-ppe"],
        "data_yaml": str(data_yaml_path.resolve()),
        "seed": seed,
        "total_valid_images": sum(s["num_images"] for s in split_stats.values()),
        "splits": split_stats,
        "warnings_count": len(warnings),
        "warnings_sample": warnings[:20],
    }
    (prepared_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    logger.info("Prepared YOLO dataset at %s (%d images)", prepared_dir, manifest["total_valid_images"])
    return manifest


def generate_eda_visualizations(prepared_dir: Path, eda_dir: Path) -> dict[str, str]:
    """Compute bounding-box statistics and save EDA plots + annotated grid."""
    eda_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = prepared_dir / "split_manifest.json"
    if not manifest_path.exists():
        raise DetectionError(f"Manifest not found in {prepared_dir}; run prepare_yolo_splits first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Class distribution plot across train / val / test
    classes = list(CONSTRUCTION_PPE_CLASSES.values())
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(classes))
    width = 0.26
    for idx, split_name in enumerate(["train", "val", "test"]):
        counts = [manifest["splits"][split_name]["class_counts"].get(c, 0) for c in classes]
        ax.bar(x + (idx - 1) * width, counts, width, label=f"{split_name} (n={manifest['splits'][split_name]['num_images']})")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("Annotation Instance Count")
    ax.set_title("Construction-PPE Dataset: Class Distribution Across Splits")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    class_dist_path = eda_dir / "class_distribution.png"
    plt.savefig(class_dist_path, dpi=150)
    plt.close(fig)

    # 2. Bounding box statistics (width, height, instances per image, resolutions)
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    instances_per_image: list[int] = []
    resolutions: list[tuple[int, int]] = []

    for split_name in ["train", "val", "test"]:
        lbl_dir = prepared_dir / "labels" / split_name
        img_dir = prepared_dir / "images" / split_name
        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            instances_per_image.append(len(lines))
            for ln in lines:
                _, _, _, w, h = map(float, ln.split())
                widths.append(w)
                heights.append(h)
                areas.append(w * h)
        for img_file in sorted(img_dir.iterdir())[:150]:
            im = cv2.imread(str(img_file))
            if im is not None:
                h_px, w_px = im.shape[:2]
                resolutions.append((w_px, h_px))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(widths[:2500], heights[:2500], alpha=0.3, s=12, color="#1f77b4")
    axes[0].set_xlabel("Normalized BBox Width")
    axes[0].set_ylabel("Normalized BBox Height")
    axes[0].set_title("Normalized BBox Dimensions")
    axes[0].grid(alpha=0.3)

    axes[1].hist(areas, bins=30, color="#ff7f0e", edgecolor="black", alpha=0.8)
    axes[1].set_xlabel("Normalized BBox Area (w * h)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("BBox Relative Area Distribution")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].hist(instances_per_image, bins=range(1, max(instances_per_image or [2]) + 2), color="#2ca02c", edgecolor="black", alpha=0.8)
    axes[2].set_xlabel("Objects per Image")
    axes[2].set_ylabel("Image Count")
    axes[2].set_title("Annotation Density per Image")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    bbox_stats_path = eda_dir / "bbox_statistics.png"
    plt.savefig(bbox_stats_path, dpi=150)
    plt.close(fig)

    # 3. Annotated sample grid (6 training images with ground truth boxes)
    train_imgs = sorted((prepared_dir / "images" / "train").iterdir())
    # Pick diverse images with >= 3 boxes
    chosen: list[Path] = []
    for p in train_imgs:
        lbl = prepared_dir / "labels" / "train" / f"{p.stem}.txt"
        if lbl.exists() and len(lbl.read_text(encoding="utf-8").splitlines()) >= 3:
            chosen.append(p)
        if len(chosen) >= 6:
            break
    if len(chosen) < 6:
        chosen = train_imgs[:6]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    palette = defaultdict(lambda: (0, 200, 120))
    for k, name in CONSTRUCTION_PPE_CLASSES.items():
        if name.startswith("no-"):
            palette[k] = (230, 50, 50)
        elif name == "person":
            palette[k] = (50, 140, 255)
        elif name == "forklift":
            palette[k] = (255, 180, 0)

    for ax, img_path in zip(axes.flat, chosen):
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        lbl_path = prepared_dir / "labels" / "train" / f"{img_path.stem}.txt"
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = int((cx - bw / 2) * iw)
            y1 = int((cy - bh / 2) * ih)
            x2 = int((cx + bw / 2) * iw)
            y2 = int((cy + bh / 2) * ih)
            color = palette[cls_id]
            cv2.rectangle(rgb, (x1, y1), (x2, y2), color, 2)
            label = CONSTRUCTION_PPE_CLASSES[cls_id]
            cv2.putText(rgb, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        ax.imshow(rgb)
        ax.set_title(img_path.name[:28], fontsize=9)
        ax.axis("off")

    plt.suptitle("Construction-PPE Ground-Truth Annotated Training Samples", fontsize=13)
    plt.tight_layout()
    sample_grid_path = eda_dir / "sample_annotated_grid.png"
    plt.savefig(sample_grid_path, dpi=150)
    plt.close(fig)

    summary_stats = {
        "total_images": manifest["total_valid_images"],
        "splits": {k: v["num_images"] for k, v in manifest["splits"].items()},
        "total_annotations": sum(v["num_annotations"] for v in manifest["splits"].values()),
        "mean_instances_per_image": float(np.mean(instances_per_image)) if instances_per_image else 0.0,
        "median_bbox_area_ratio": float(np.median(areas)) if areas else 0.0,
        "sample_resolutions_wh": list({f"{w}x{h}" for w, h in resolutions})[:10],
        "plots": {
            "class_distribution": str(class_dist_path),
            "bbox_statistics": str(bbox_stats_path),
            "sample_annotated_grid": str(sample_grid_path),
        },
    }
    eda_summary_path = eda_dir / "dataset_summary.json"
    eda_summary_path.write_text(json.dumps(summary_stats, indent=2), encoding="utf-8")
    logger.info("Saved EDA plots and summary to %s", eda_dir)
    return {
        "class_distribution": str(class_dist_path),
        "bbox_statistics": str(bbox_stats_path),
        "sample_annotated_grid": str(sample_grid_path),
        "dataset_summary": str(eda_summary_path),
    }


def run_dataset_pipeline(settings: AppSettings | None = None, force: bool = False) -> dict[str, Any]:
    """Execute end-to-end dataset download, validation, splitting, and EDA."""
    cfg = settings or load_settings()
    datasets_dir = cfg.resolve_path(cfg.paths.datasets_dir)
    eda_dir = cfg.resolve_path(cfg.paths.eda_dir)

    raw_extract = download_construction_ppe(datasets_dir / "raw", force=force)
    prepared_dir = datasets_dir / "construction-ppe-prepared"
    manifest = prepare_yolo_splits(raw_extract, prepared_dir, force=force)
    plots = generate_eda_visualizations(prepared_dir, eda_dir)
    return {"manifest": manifest, "eda_artifacts": plots}


if __name__ == "__main__":
    result = run_dataset_pipeline()
    print(json.dumps(result, indent=2))
