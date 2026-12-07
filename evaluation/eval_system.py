"""Step 10.5: End-to-end application latency, throughput, and error-handling evaluation."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.pipeline.copilot import IndustrialSafetyCopilot
from src.utils.exceptions import (
    AgentExecutionError,
    MediaProcessingError,
    RAGPipelineError,
)


def evaluate_system_end_to_end(include_vlm: bool = True) -> dict[str, Any]:
    """Measure per-stage latencies on real media and validate error-handling safeguards."""
    settings = load_settings()
    copilot = IndustrialSafetyCopilot(settings=settings)
    copilot.rag_pipeline.ensure_ready()

    sample_dir = settings.resolve_path(settings.paths.sample_media_dir)
    images = sorted(p for p in sample_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    videos = sorted(p for p in sample_dir.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov"})

    if not images:
        test_dir = settings.resolve_path(settings.paths.datasets_dir) / "construction-ppe-prepared" / "images" / "test"
        images = sorted(test_dir.glob("*"))[:2]

    image_runs: list[dict[str, Any]] = []
    for img in images[:2]:
        t0 = time.perf_counter()
        out = copilot.run_full_inspection(
            media_path=img,
            inspector_question="Identify workers, visible PPE, and potential hazards.",
            run_vlm=include_vlm,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        image_runs.append(
            {
                "media": img.name,
                "cv_latency_ms": out["cv_result"].latency_ms,
                "vlm_latency_ms": out["vlm_result"].latency_ms if out["vlm_result"] else 0.0,
                "rag_latency_ms": out["rag_result"].latency_ms,
                "total_latency_ms": round(total_ms, 2),
                "detections": len(out["cv_result"].detections),
                "citations": len(out["rag_result"].citations),
                "report_id": out["report"].report_id,
            }
        )

    video_runs: list[dict[str, Any]] = []
    for vid in videos[:1]:
        t0 = time.perf_counter()
        cv_res = copilot.inspect_media(vid)
        total_ms = (time.perf_counter() - t0) * 1000.0
        video_runs.append(
            {
                "media": vid.name,
                "sampled_frames": cv_res.sampled_frames,
                "cv_latency_ms": round(total_ms, 2),
                "detections": len(cv_res.detections),
            }
        )

    # Error-handling verification suite
    error_checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        corrupt_img = tmp_dir / "corrupt.jpg"
        corrupt_img.write_bytes(b"not-an-image")
        bad_ext = tmp_dir / "notes.docx"
        bad_ext.write_text("hello", encoding="utf-8")

        checks = [
            ("missing_media_file", lambda: copilot.inspect_media(tmp_dir / "does_not_exist.jpg"), MediaProcessingError),
            ("corrupt_image_bytes", lambda: copilot.inspect_media(corrupt_img), MediaProcessingError),
            ("unsupported_extension", lambda: copilot.inspect_media(bad_ext), MediaProcessingError),
            ("empty_rag_query", lambda: copilot.query_safety_manuals("   "), RAGPipelineError),
            ("empty_agent_query", lambda: copilot.run_agent("   "), AgentExecutionError),
        ]
        for name, fn, expected_exc in checks:
            caught = False
            detail = ""
            try:
                fn()
            except expected_exc as exc:
                caught = True
                detail = str(exc)
            except Exception as exc:
                detail = f"Unexpected {type(exc).__name__}: {exc}"
            error_checks.append({"check": name, "handled_gracefully": caught, "detail": detail})

    mean_total = (
        round(sum(r["total_latency_ms"] for r in image_runs) / len(image_runs), 2)
        if image_runs
        else 0.0
    )
    output = {
        "device": copilot.device,
        "include_vlm": include_vlm,
        "summary": {
            "images_benchmarked": len(image_runs),
            "videos_benchmarked": len(video_runs),
            "mean_total_latency_ms": mean_total,
            "error_checks_passed": sum(1 for c in error_checks if c["handled_gracefully"]),
            "error_checks_total": len(error_checks),
        },
        "image_runs": image_runs,
        "video_runs": video_runs,
        "error_handling_checks": error_checks,
    }
    out_json = settings.resolve_path(settings.paths.eval_results_dir) / "system_eval_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(evaluate_system_end_to_end(), indent=2))
