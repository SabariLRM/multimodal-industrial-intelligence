"""Unit tests for CV-VLM fusion and provenance separation."""

from __future__ import annotations

from pathlib import Path

from src.schemas import BoundingBox, Detection, MediaAnalysisResult, PPEComplianceSummary
from src.vlm.scene_analyzer import SceneAnalyzer, _fuse_cv_and_vlm_findings


def test_cv_vlm_fusion_separates_predictions_and_flags_context() -> None:
    cv_res = MediaAnalysisResult(
        media_path="sample.jpg",
        media_type="image",
        width=640,
        height=480,
        detections=[
            Detection(
                label="person",
                confidence=0.91,
                bbox=BoundingBox(x1=10, y1=10, x2=100, y2=300),
                category="person",
            ),
            Detection(
                label="no-helmet",
                confidence=0.84,
                bbox=BoundingBox(x1=35, y1=12, x2=70, y2=55),
                category="ppe_missing",
            ),
        ],
        compliance_summary=PPEComplianceSummary(
            workers_detected=1,
            missing_ppe_candidates={"no-helmet": 1},
            advisory_notes=["Candidate missing-PPE flagged: no-helmet."],
        ),
    )

    findings = _fuse_cv_and_vlm_findings(
        cv_result=cv_res,
        visual_summary="Worker standing on a scaffold near a forklift.",
        vqa_answer="No hard hat is visible on the worker.",
    )
    joined = "\n".join(findings)
    assert "[CV Prediction Summary]" in joined
    assert "[Cross-Modal Recommendation]" in joined
    assert "[VLM Hazard Context]" in joined
    assert "not verified regulatory violations" in joined


def test_scene_analyzer_with_mocked_ask(tmp_path: Path, monkeypatch) -> None:
    img = tmp_path / "site.jpg"
    img.write_bytes(b"fake")

    analyzer = SceneAnalyzer()
    monkeypatch.setattr(
        analyzer,
        "ask_image",
        lambda path, prompt: "A warehouse worker near pallets wearing a high-visibility vest.",
    )
    result = analyzer.analyze_scene(img, question="What PPE is visible?")
    assert result.visual_summary != ""
    assert result.vqa_answer != ""
    assert "requiring verification" in result.disclaimer.lower()
