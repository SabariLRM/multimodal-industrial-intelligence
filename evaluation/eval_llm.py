"""Step 10.3: Evaluate LLM answer relevance, context groundedness, and citation fidelity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.rag.pipeline import SafetyRAGPipeline

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmark_data" / "rag_benchmark.json"


def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def evaluate_llm_groundedness(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    max_queries: int = 5,
) -> dict[str, Any]:
    """Evaluate generated RAG answers for semantic relevance, groundedness, and citation presence."""
    settings = load_settings()
    rag = SafetyRAGPipeline(settings=settings)
    rag.ensure_ready()
    emb = rag.vector_store.embeddings

    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    queries = data.get("in_domain_queries", [])[:max_queries]
    ood_queries = data.get("out_of_domain_queries", [])[:2]

    records: list[dict[str, Any]] = []
    relevances: list[float] = []
    groundedness_scores: list[float] = []
    citation_hits: list[float] = []

    for item in queries:
        res = rag.answer(item["query"], top_k=3, score_threshold=0.58)
        ans_vec = emb.embed_query(res.answer)
        q_vec = emb.embed_query(item["query"])
        relevance = _cosine(q_vec, ans_vec)

        passage_sims = [
            _cosine(ans_vec, emb.embed_query(p.content)) for p in res.retrieved_passages
        ]
        groundedness = max(passage_sims, default=0.0)
        has_citation = any(
            c.source_file in res.answer or f"p. {c.page_number}" in res.answer
            for c in res.citations
        )

        relevances.append(relevance)
        groundedness_scores.append(groundedness)
        citation_hits.append(1.0 if has_citation else 0.0)
        records.append(
            {
                "id": item["id"],
                "query": item["query"],
                "answer_preview": res.answer[:280],
                "answer_relevance_cosine": round(relevance, 4),
                "context_groundedness_cosine": round(groundedness, 4),
                "has_verified_citation": has_citation,
                "abstained": res.abstained,
                "latency_ms": res.latency_ms,
            }
        )

    ood_records: list[dict[str, Any]] = []
    for ood in ood_queries:
        res = rag.answer(ood["query"], top_k=3, score_threshold=ood.get("abstention_threshold", 0.50))
        ood_records.append(
            {
                "query": ood["query"],
                "abstained": res.abstained,
                "max_score": res.max_score,
            }
        )

    output = {
        "llm_backend": f"{settings.llm.backend}:{settings.llm.model_id}",
        "embedding_evaluator": settings.rag.embedding_model_id,
        "summary": {
            "evaluated_in_domain_queries": len(records),
            "mean_answer_relevance": round(sum(relevances) / max(1, len(relevances)), 4),
            "mean_context_groundedness": round(
                sum(groundedness_scores) / max(1, len(groundedness_scores)), 4
            ),
            "citation_inclusion_rate": round(
                sum(citation_hits) / max(1, len(citation_hits)), 4
            ),
            "ood_abstention_rate": round(
                sum(1 for o in ood_records if o["abstained"]) / max(1, len(ood_records)), 4
            ),
        },
        "results": records,
        "ood_abstention_checks": ood_records,
    }
    out_json = settings.resolve_path(settings.paths.eval_results_dir) / "llm_eval_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(evaluate_llm_groundedness(), indent=2))
