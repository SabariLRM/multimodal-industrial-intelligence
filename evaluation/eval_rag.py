"""Step 10.2: Evaluate RAG retrieval (Recall@K, Precision@K, MRR, Citation Correctness, Abstention)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.rag.pipeline import SafetyRAGPipeline

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmark_data" / "rag_benchmark.json"


def _is_passage_relevant(content: str, source_file: str, item: dict[str, Any]) -> bool:
    expected_files = {f.lower() for f in item.get("expected_sources", [])}
    if expected_files and source_file.lower() not in expected_files:
        return False
    keywords = [k.lower() for k in item.get("expected_keywords", [])]
    low = content.lower()
    return any(kw in low for kw in keywords)


def evaluate_rag_benchmark(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    top_k: int = 4,
    search_types: tuple[str, ...] = ("similarity", "mmr"),
) -> dict[str, Any]:
    """Run quantitative retrieval and citation correctness benchmarks over indexed manuals."""
    settings = load_settings()
    rag = SafetyRAGPipeline(settings=settings)
    rag.ensure_ready()

    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    in_domain = data.get("in_domain_queries", [])
    out_of_domain = data.get("out_of_domain_queries", [])

    strategy_results: dict[str, Any] = {}
    for strategy in search_types:
        per_query: list[dict[str, Any]] = []
        recalls: list[float] = []
        precisions: list[float] = []
        mrrs: list[float] = []
        citation_correct_flags: list[float] = []
        latencies_ms: list[float] = []

        for item in in_domain:
            t0 = time.perf_counter()
            passages = rag.retrieve(item["query"], top_k=top_k, search_type=strategy)  # type: ignore[arg-type]
            latency = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(latency)

            rel_flags = [
                _is_passage_relevant(p.content, p.metadata.source_file, item) for p in passages
            ]
            # Recall@K against expected topic keywords found in retrieved passages
            expected_kws = [k.lower() for k in item.get("expected_keywords", [])]
            combined_text = " ".join(p.content.lower() for p in passages)
            covered_kws = sum(1 for kw in expected_kws if kw in combined_text)
            recall_at_k = (covered_kws / len(expected_kws)) if expected_kws else (1.0 if any(rel_flags) else 0.0)
            precision_at_k = (sum(rel_flags) / len(passages)) if passages else 0.0

            rr = 0.0
            for rank, is_rel in enumerate(rel_flags, start=1):
                if is_rel:
                    rr = 1.0 / rank
                    break

            # Citation correctness: at least one top passage matches expected source file and valid page >= 1
            expected_sources = {s.lower() for s in item.get("expected_sources", [])}
            citation_valid = any(
                (not expected_sources or p.metadata.source_file.lower() in expected_sources)
                and p.metadata.page_number >= 1
                and p.score >= settings.rag.score_threshold
                for p in passages
            )

            recalls.append(recall_at_k)
            precisions.append(precision_at_k)
            mrrs.append(rr)
            citation_correct_flags.append(1.0 if citation_valid else 0.0)
            per_query.append(
                {
                    "id": item["id"],
                    "query": item["query"],
                    "recall_at_k": round(recall_at_k, 4),
                    "precision_at_k": round(precision_at_k, 4),
                    "reciprocal_rank": round(rr, 4),
                    "citation_valid": citation_valid,
                    "top_score": passages[0].score if passages else 0.0,
                    "top_sources": [
                        f"{p.metadata.source_file}:p.{p.metadata.page_number}" for p in passages
                    ],
                    "latency_ms": round(latency, 2),
                }
            )

        # Out-of-domain hallucination abstention check (using threshold gate)
        abstention_cases: list[dict[str, Any]] = []
        for ood_q in out_of_domain:
            passages = rag.retrieve(ood_q["query"], top_k=top_k, search_type=strategy)  # type: ignore[arg-type]
            max_score = max((p.score for p in passages), default=0.0)
            abstained = max_score < ood_q.get("abstention_threshold", 0.50)
            abstention_cases.append(
                {
                    "query": ood_q["query"],
                    "max_score": round(max_score, 4),
                    "abstained": abstained,
                }
            )

        strategy_results[strategy] = {
            "top_k": top_k,
            "mean_recall_at_k": round(sum(recalls) / max(1, len(recalls)), 4),
            "mean_precision_at_k": round(sum(precisions) / max(1, len(precisions)), 4),
            "mrr": round(sum(mrrs) / max(1, len(mrrs)), 4),
            "citation_correctness": round(
                sum(citation_correct_flags) / max(1, len(citation_correct_flags)), 4
            ),
            "abstention_accuracy": round(
                sum(1 for c in abstention_cases if c["abstained"]) / max(1, len(abstention_cases)), 4
            ),
            "mean_retrieval_latency_ms": round(
                sum(latencies_ms) / max(1, len(latencies_ms)), 2
            ),
            "per_query": per_query,
            "abstention_checks": abstention_cases,
        }

    primary = strategy_results[search_types[0]]
    output = {
        "benchmark_file": str(benchmark_path),
        "embedding_model": settings.rag.embedding_model_id,
        "summary": {
            "primary_strategy": search_types[0],
            "top_k": top_k,
            "mean_recall_at_k": primary["mean_recall_at_k"],
            "mean_precision_at_k": primary["mean_precision_at_k"],
            "mrr": primary["mrr"],
            "citation_correctness": primary["citation_correctness"],
            "abstention_accuracy": primary["abstention_accuracy"],
        },
        "strategies": strategy_results,
    }
    out_json = settings.resolve_path(settings.paths.eval_results_dir) / "rag_eval_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(evaluate_rag_benchmark(), indent=2))
