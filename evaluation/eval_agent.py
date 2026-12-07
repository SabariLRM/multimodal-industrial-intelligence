"""Step 10.4: Evaluate LangChain AI Agent tool selection accuracy and execution success rate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.safety_agent import SafetyInspectionAgent
from src.config import load_settings


def evaluate_agent_suite() -> dict[str, Any]:
    """Run real multi-intent test scenarios through SafetyInspectionAgent."""
    settings = load_settings()
    agent = SafetyInspectionAgent(settings=settings)
    agent.rag_pipeline.ensure_ready()

    sample_dir = settings.resolve_path(settings.paths.sample_media_dir)
    sample_images = sorted(
        p for p in sample_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not sample_images:
        test_imgs = sorted(
            (settings.resolve_path(settings.paths.datasets_dir) / "construction-ppe-prepared" / "images" / "test").glob("*")
        )
        sample_img = str(test_imgs[0]) if test_imgs else ""
    else:
        sample_img = str(sample_images[0])

    test_cases = [
        {
            "id": "agent_01_rag_lookup",
            "query": "What does OSHA say about protective helmets and head protection requirements?",
            "media_path": None,
            "expected_any_tools": ["retrieve_safety_procedures"],
        },
        {
            "id": "agent_02_ppe_detection",
            "query": "Detect workers and PPE items (helmets, vests) in this attached image.",
            "media_path": sample_img,
            "expected_any_tools": ["detect_ppe_objects"],
        },
        {
            "id": "agent_03_media_metadata",
            "query": "Inspect the media properties, resolution, and format of the attached file.",
            "media_path": sample_img,
            "expected_any_tools": ["analyze_industrial_media", "detect_ppe_objects"],
        },
        {
            "id": "agent_04_full_report",
            "query": (
                "Detect PPE objects in the attached site photo, check OSHA hard hat rules, "
                "and generate an inspection report."
            ),
            "media_path": sample_img,
            "expected_any_tools": ["generate_inspection_report", "detect_ppe_objects"],
        },
        {
            "id": "agent_05_vlm_scene",
            "query": "Use visual scene understanding to describe the workplace scene and any hazards in the attached image.",
            "media_path": sample_img,
            "expected_any_tools": ["understand_visual_scene"],
        },
        {
            "id": "agent_06_explicit_report",
            "query": "Generate a formal safety inspection report for the attached image focusing on PPE and OSHA procedures.",
            "media_path": sample_img,
            "expected_any_tools": ["generate_inspection_report"],
        },
    ]

    results: list[dict[str, Any]] = []
    tool_matches = 0
    exec_successes = 0
    latencies: list[float] = []

    for case in test_cases:
        if case["media_path"] == "":
            continue
        resp = agent.run(case["query"], media_path=case["media_path"])
        called_tools = [t.tool_name for t in resp.tool_traces]
        expected = set(case["expected_any_tools"])
        matched = bool(expected.intersection(called_tools))
        all_tools_ok = bool(resp.tool_traces) and all(t.status == "success" for t in resp.tool_traces)
        case_success = resp.success and all_tools_ok

        tool_matches += int(matched)
        exec_successes += int(case_success)
        latencies.append(resp.total_latency_ms)

        results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_any_tools": case["expected_any_tools"],
                "actual_tools_called": called_tools,
                "tool_selection_correct": matched,
                "execution_success": case_success,
                "latency_ms": resp.total_latency_ms,
                "final_answer_preview": resp.final_answer[:220],
            }
        )

    n = max(1, len(results))
    output = {
        "llm_backend": f"{settings.llm.backend}:{settings.llm.model_id}",
        "summary": {
            "total_scenarios": len(results),
            "tool_selection_accuracy": round(tool_matches / n, 4),
            "execution_success_rate": round(exec_successes / n, 4),
            "mean_latency_ms": round(sum(latencies) / n, 2),
        },
        "scenarios": results,
    }
    out_json = settings.resolve_path(settings.paths.eval_results_dir) / "agent_eval_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(evaluate_agent_suite(), indent=2))
