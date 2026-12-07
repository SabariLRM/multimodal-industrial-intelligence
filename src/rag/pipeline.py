"""End-to-end RAG pipeline with configurable retrieval, citations, and hallucination guards."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import AppSettings, load_settings
from src.llm.provider import build_chat_model
from src.nlp.document_processor import SafetyDocumentProcessor, download_public_manuals
from src.rag.vector_store import SafetyVectorStore
from src.schemas import Citation, RAGResponse, RetrievedPassage
from src.utils.exceptions import RAGPipelineError
from src.utils.logger import get_logger

logger = get_logger("safety_copilot.rag_pipeline")

RAG_SYSTEM_PROMPT = (
    "You are an industrial safety compliance assistant. Answer the user's question strictly "
    "using ONLY the provided retrieved safety manual excerpts.\n"
    "Rules:\n"
    "1. Every factual requirement or procedure you state MUST be supported by the retrieved excerpts "
    "and cited inline using [source_file, p. X].\n"
    "2. If the retrieved excerpts do not contain enough evidence to answer the question, explicitly say: "
    "'Insufficient evidence in the indexed safety manuals to answer this question.'\n"
    "3. Never fabricate OSHA section numbers, measurements, or rules not present in the context.\n"
    "4. Treat automated assessments as advisory references requiring human safety officer verification."
)


class SafetyRAGPipeline:
    """Retrieval-Augmented Generation pipeline grounded in industrial safety manuals."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        vector_store: SafetyVectorStore | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.vector_store = vector_store or SafetyVectorStore(settings=self.settings)
        self.doc_processor = SafetyDocumentProcessor(settings=self.settings)
        self._chat_model: BaseChatModel | None = chat_model

    @property
    def chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            self._chat_model = build_chat_model(self.settings)
        return self._chat_model

    def ingest_manuals_directory(
        self,
        manuals_dir: Path | str | None = None,
        download_defaults: bool = True,
        rebuild: bool = True,
    ) -> dict[str, Any]:
        """Ingest safety manuals from disk (downloading public OSHA PDFs if missing) into FAISS."""
        target_dir = (
            Path(manuals_dir)
            if manuals_dir is not None
            else self.settings.resolve_path(self.settings.paths.manuals_dir)
        )
        if download_defaults and (not target_dir.exists() or not any(target_dir.glob("*.pdf"))):
            download_public_manuals(target_dir)

        chunks = self.doc_processor.process_directory(target_dir)
        if rebuild or not self.vector_store.is_persisted:
            return self.vector_store.build_from_documents(chunks, save=True)
        return self.vector_store.add_documents(chunks, save=True)

    def ingest_single_file(self, file_path: Path | str) -> dict[str, Any]:
        """Add a single newly uploaded safety document (PDF/TXT/MD) to the FAISS store."""
        chunks = self.doc_processor.process_file(file_path)
        return self.vector_store.add_documents(chunks, save=True)

    def ensure_ready(self) -> None:
        """Ensure the FAISS index is loaded or initialized from manuals."""
        if self.vector_store.is_persisted:
            if self.vector_store._vectorstore is None:
                self.vector_store.load()
            return
        self.ingest_manuals_directory(download_defaults=True, rebuild=True)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        search_type: Literal["similarity", "mmr"] | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve relevant safety manual chunks with scores and page metadata."""
        self.ensure_ready()
        return self.vector_store.search(query=query, top_k=top_k, search_type=search_type)

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        search_type: Literal["similarity", "mmr"] | None = None,
    ) -> RAGResponse:
        """Retrieve safety manual context and generate a cited, hallucination-guarded response."""
        start = time.perf_counter()
        if not query or not query.strip():
            raise RAGPipelineError("RAG query cannot be empty.")

        threshold = (
            self.settings.rag.score_threshold if score_threshold is None else score_threshold
        )
        passages = self.retrieve(query=query, top_k=top_k, search_type=search_type)
        max_score = max((p.score for p in passages), default=0.0)
        filtered = [p for p in passages if p.score >= threshold]

        # Hallucination guard 1: Abstain if retrieval confidence is below threshold
        if not filtered or max_score < threshold:
            reason = (
                f"Maximum retrieval cosine similarity ({max_score:.3f}) is below configured "
                f"threshold ({threshold:.3f})."
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RAGResponse(
                query=query,
                answer=(
                    "Insufficient verified safety manual context was retrieved to answer this "
                    f"question reliably ({reason}). Please upload a relevant SOP/OSHA document "
                    "or refine the query."
                ),
                citations=[],
                retrieved_passages=passages,
                max_score=round(max_score, 4),
                is_grounded=False,
                abstained=True,
                abstention_reason=reason,
                latency_ms=round(elapsed_ms, 2),
            )

        context_blocks: list[str] = []
        citations: list[Citation] = []
        for idx, passage in enumerate(filtered, start=1):
            meta = passage.metadata
            excerpt = passage.content[:220].replace("\n", " ").strip()
            if len(passage.content) > 220:
                excerpt += "..."
            context_blocks.append(
                f"[{idx}] Source: {meta.document_title} | File: {meta.source_file} | "
                f"Page: {meta.page_number} | Similarity: {passage.score:.3f}\n"
                f"Content:\n{passage.content}"
            )
            citations.append(
                Citation(
                    source_file=meta.source_file,
                    document_title=meta.document_title,
                    page_number=meta.page_number,
                    chunk_id=meta.chunk_id,
                    score=passage.score,
                    excerpt=excerpt,
                )
            )

        user_prompt = (
            f"Safety Manual Excerpts:\n\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nInspector Question: {query}\n\n"
            "Provide a concise, well-structured answer with inline citations [source_file, p. X]."
        )

        try:
            ai_msg = self.chat_model.invoke(
                [
                    SystemMessage(content=RAG_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            answer_text = str(ai_msg.content).strip()
        except Exception as exc:
            raise RAGPipelineError(f"LLM synthesis failed during RAG generation: {exc}") from exc

        # Hallucination guard 2: Check for explicit refusal or append provenance footer if missing
        low_ans = answer_text.lower()
        insufficient = "insufficient evidence" in low_ans
        has_inline_citation = any(c.source_file in answer_text or f"p. {c.page_number}" in answer_text for c in citations)
        if not insufficient and not has_inline_citation and citations:
            refs = "; ".join(f"{c.source_file}, p. {c.page_number}" for c in citations[:3])
            answer_text = f"{answer_text}\n\nSources referenced: [{refs}]"

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RAGResponse(
            query=query,
            answer=answer_text,
            citations=citations,
            retrieved_passages=filtered,
            max_score=round(max_score, 4),
            is_grounded=not insufficient and bool(citations),
            abstained=insufficient,
            abstention_reason="LLM indicated retrieved passages lacked required evidence." if insufficient else None,
            latency_ms=round(elapsed_ms, 2),
        )
