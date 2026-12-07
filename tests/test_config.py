"""Unit tests for configuration, logging, and schema validation."""

from __future__ import annotations

from pathlib import Path

from src.config import load_settings, resolve_device
from src.schemas import BoundingBox, Detection, InspectionReport, PPEComplianceSummary
from src.utils.logger import setup_logger


def test_load_settings_and_directories() -> None:
    load_settings.cache_clear()
    settings = load_settings()
    assert settings.app.name == "Multimodal Industrial Safety Inspection Copilot"
    assert settings.vision.confidence_threshold > 0
    assert settings.resolve_path(settings.paths.manuals_dir).exists()
    assert settings.resolve_path(settings.paths.models_dir).exists()


def test_resolve_device_returns_valid_backend() -> None:
    device = resolve_device("auto")
    assert device in {"cpu", "mps", "cuda"}
    assert resolve_device("cpu") == "cpu"


def test_logger_no_duplicate_handlers(tmp_path: Path) -> None:
    log_file = tmp_path / "test.log"
    logger1 = setup_logger("test_copilot_logger", "INFO", log_file=log_file)
    logger2 = setup_logger("test_copilot_logger", "DEBUG", log_file=log_file)
    assert logger1 is logger2
    assert len(logger2.handlers) == 2
    logger2.debug("Structured debug test")
    assert "Structured debug test" in log_file.read_text(encoding="utf-8")


def test_schemas_and_report_markdown() -> None:
    det = Detection(
        label="helmet",
        confidence=0.91,
        bbox=BoundingBox(x1=10, y1=20, x2=50, y2=60),
        category="ppe_present",
    )
    assert det.bbox.width == 40
    assert det.bbox.height == 40
    summary = PPEComplianceSummary(workers_detected=1, ppe_items_detected={"helmet": 1})
    assert summary.requires_human_verification is True
    report = InspectionReport(
        report_id="TEST-001",
        executive_summary="Routine check complete.",
        advisory_recommendations=["Verify chin strap fastening manually."],
    )
    md = report.to_markdown()
    assert "TEST-001" in md
    assert "Human Verification Required" in md
