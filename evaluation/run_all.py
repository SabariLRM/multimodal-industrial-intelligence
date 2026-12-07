"""Consolidated runner to generate and summarize all Step 10 evaluation metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.eval_agent import evaluate_agent_suite
from evaluation.eval_llm import evaluate_llm_groundedness
from evaluation.eval_rag import evaluate_rag_benchmark
from evaluation.eval_system import evaluate_system_end_to_end
from src.config import load_settings, resolve_device
from src.vision.ppe_detector import verify_model_ppe_support
from src.vision.train_yolo import evaluate_yolo_on_split


def _format_summary_markdown(results: dict[str, Any]) -> str:
    lines = ["# Evaluation Summary (Measured Results)", ""]

    det = results.get("detection")
    if det and "overall" in det:
        ov = det["overall"]
        lines.extend(
            [
                "## 1. Object Detection (YOLO PPE Model — Held-Out Test Split)",
                f"- **Weights:** `{det.get('weights')}`",
                f"- **Precision:** `{ov['precision']:.4f}`",
                f"- **Recall:** `{ov['recall']:.4f}`",
                f"- **mAP@50:** `{ov['map50']:.4f}`",
                f"- **mAP@50-95:** `{ov['map50_95']:.4f}`",
                "",
            ]
        )

    rag = results.get("rag")
    if rag and "summary" in rag:
        s = rag["summary"]
        lines.extend(
            [
                "## 2. RAG Retrieval Benchmark",
                f"- **Embedding Model:** `{rag.get('embedding_model')}`",
                f"- **Mean Recall@{s['top_k']}:** `{s['mean_recall_at_k']:.4f}`",
                f"- **Mean Precision@{s['top_k']}:** `{s['mean_precision_at_k']:.4f}`",
                f"- **MRR:** `{s['mrr']:.4f}`",
                f"- **Citation Correctness:** `{s['citation_correctness']:.4f}`",
                f"- **Abstention Accuracy:** `{s['abstention_accuracy']:.4f}`",
                "",
            ]
        )

    llm = results.get("llm")
    if llm and "summary" in llm:
        s = llm["summary"]
        lines.extend(
            [
                "## 3. LLM Answer Relevance & Groundedness",
                f"- **LLM Backend:** `{llm.get('llm_backend')}`",
                f"- **Mean Answer Relevance (Cosine):** `{s['mean_answer_relevance']:.4f}`",
                f"- **Mean Context Groundedness (Cosine):** `{s['mean_context_groundedness']:.4f}`",
                f"- **Citation Inclusion Rate:** `{s['citation_inclusion_rate']:.4f}`",
                f"- **OOD Abstention Rate:** `{s['ood_abstention_rate']:.4f}`",
                "",
            ]
        )

    ag = results.get("agent")
    if ag and "summary" in ag:
        s = ag["summary"]
        lines.extend(
            [
                "## 4. AI Agent (LangChain Tool-Calling)",
                f"- **Scenarios Tested:** `{s['total_scenarios']}`",
                f"- **Tool Selection Accuracy:** `{s['tool_selection_accuracy']:.4f}`",
                f"- **Execution Success Rate:** `{s['execution_success_rate']:.4f}`",
                f"- **Mean Latency:** `{s['mean_latency_ms']:.2f} ms`",
                "",
            ]
        )

    sys_res = results.get("system")
    if sys_res and "summary" in sys_res:
        s = sys_res["summary"]
        lines.extend(
            [
                "## 5. End-to-End Application Latency & Error Handling",
                f"- **Device:** `{sys_res.get('device')}`",
                f"- **Mean Full Inspection Latency:** `{s['mean_total_latency_ms']:.2f} ms`",
                f"- **Error Handling Checks Passed:** `{s['error_checks_passed']} / {s['error_checks_total']}`",
                "",
            ]
        )

    return "\n".join(lines)


def main() -> None:
    settings = load_settings()
    eval_dir = settings.resolve_path(settings.paths.eval_results_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(settings.device)

    all_results: dict[str, Any] = {}

    weights = settings.resolve_path(settings.vision.finetuned_weights)
    data_yaml = settings.resolve_path(settings.paths.datasets_dir) / "construction-ppe-prepared" / "data.yaml"
    if weights.exists() and data_yaml.exists():
        det = evaluate_yolo_on_split(
            weights_path=weights,
            data_yaml=data_yaml,
            split="test",
            imgsz=settings.vision.image_size,
            device=device,
            output_json=eval_dir / "yolo_test_metrics.json",
        )
        det["baseline_coco_audit"] = verify_model_ppe_support(
            settings.vision.base_model, expected_classes=settings.vision.target_classes
        )
        (eval_dir / "yolo_test_metrics.json").write_text(json.dumps(det, indent=2), encoding="utf-8")
        all_results["detection"] = det

    all_results["rag"] = evaluate_rag_benchmark()
    all_results["llm"] = evaluate_llm_groundedness()
    all_results["agent"] = evaluate_agent_suite()
    all_results["system"] = evaluate_system_end_to_end(include_vlm=True)

    summary_md = _format_summary_markdown(all_results)
    (eval_dir / "EVALUATION_SUMMARY.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)


if __name__ == "__main__":
    main()
