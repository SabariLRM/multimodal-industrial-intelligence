"""FAISS vector store management using Sentence Transformers embeddings."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import AppSettings, load_settings, resolve_device
from src.schemas import DocumentChunkMetadata, RetrievedPassage
from src.utils.exceptions import RAGPipelineError
from src.utils.logger import get_logger

logger = get_logger("safety_copilot.vector_store")


class SafetyVectorStore:
    """Manages Sentence-Transformer embeddings and persisted FAISS index."""

    def __init__(
        self,
        index_dir: Path | str | None = None,
        embedding_model_id: str | None = None,
        settings: AppSettings | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.index_dir = (
            Path(index_dir)
            if index_dir is not None
            else self.settings.resolve_path(self.settings.paths.vector_store_dir)
        )
        self.embedding_model_id = embedding_model_id or self.settings.rag.embedding_model_id
        self.device = resolve_device(self.settings.device)
        self._embeddings: HuggingFaceEmbeddings | None = None
        self._vectorstore: FAISS | None = None

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Lazily initialize normalized Sentence Transformer embeddings."""
        if self._embeddings is None:
            logger.info("Loading embedding model %s on %s", self.embedding_model_id, self.device)
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model_id,
                model_kwargs={"device": self.device},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    @property
    def is_persisted(self) -> bool:
        return (self.index_dir / "index.faiss").exists() and (self.index_dir / "index.pkl").exists()

    def build_from_documents(self, documents: list[Document], save: bool = True) -> dict[str, Any]:
        """Create a fresh FAISS index from document chunks and optionally persist it."""
        if not documents:
            raise RAGPipelineError("Cannot build FAISS index from an empty document list.")

        try:
            self._vectorstore = FAISS.from_documents(
                documents,
                self.embeddings,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
        except Exception as exc:
            raise RAGPipelineError(f"Failed to build FAISS index: {exc}") from exc

        manifest = self._build_manifest(documents)
        if save:
            self.save(manifest=manifest)
        logger.info("Built FAISS index with %d chunks across %d document(s)", len(documents), len(manifest["sources"]))
        return manifest

    def add_documents(self, documents: list[Document], save: bool = True) -> dict[str, Any]:
        """Append new document chunks into an existing FAISS index (or create one if empty)."""
        if not documents:
            raise RAGPipelineError("Cannot add empty document list to FAISS index.")

        if self._vectorstore is None:
            if self.is_persisted:
                self.load()
            else:
                return self.build_from_documents(documents, save=save)

        assert self._vectorstore is not None
        self._vectorstore.add_documents(documents)
        existing_manifest = self.get_manifest()
        merged_docs_meta = existing_manifest.get("sources", {})
        for d in documents:
            src = str(d.metadata.get("source_file", "unknown"))
            entry = merged_docs_meta.setdefault(
                src,
                {
                    "document_title": d.metadata.get("document_title", src),
                    "chunk_count": 0,
                    "pages": [],
                },
            )
            entry["chunk_count"] += 1
            page = int(d.metadata.get("page_number", 1))
            if page not in entry["pages"]:
                entry["pages"].append(page)
                entry["pages"].sort()

        manifest = {
            "embedding_model_id": self.embedding_model_id,
            "total_chunks": sum(v["chunk_count"] for v in merged_docs_meta.values()),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sources": merged_docs_meta,
        }
        if save:
            self.save(manifest=manifest)
        return manifest

    def save(self, manifest: dict[str, Any] | None = None) -> None:
        """Persist FAISS index and manifest metadata to disk."""
        if self._vectorstore is None:
            raise RAGPipelineError("No FAISS vector store in memory to save.")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._vectorstore.save_local(str(self.index_dir))
        if manifest is not None:
            (self.index_dir / "index_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

    def load(self) -> None:
        """Load persisted FAISS index from disk."""
        if not self.is_persisted:
            raise RAGPipelineError(f"Persisted FAISS index not found at {self.index_dir}")
        try:
            self._vectorstore = FAISS.load_local(
                str(self.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
        except Exception as exc:
            raise RAGPipelineError(f"Failed to load FAISS index from {self.index_dir}: {exc}") from exc

    def get_manifest(self) -> dict[str, Any]:
        """Read saved index manifest summary."""
        manifest_path = self.index_dir / "index_manifest.json"
        if manifest_path.exists():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        return {"embedding_model_id": self.embedding_model_id, "total_chunks": 0, "sources": {}}

    def search(
        self,
        query: str,
        top_k: int | None = None,
        search_type: Literal["similarity", "mmr"] | None = None,
        fetch_k: int | None = None,
        mmr_lambda: float | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve ranked passages with normalized cosine similarity scores."""
        if not query or not query.strip():
            raise RAGPipelineError("Search query cannot be empty.")

        if self._vectorstore is None:
            self.load()
        assert self._vectorstore is not None

        k = top_k or self.settings.rag.top_k
        mode = (search_type or self.settings.rag.search_type).lower()
        fk = fetch_k or self.settings.rag.fetch_k
        lam = self.settings.rag.mmr_lambda if mmr_lambda is None else mmr_lambda

        if mode == "mmr":
            docs = self._vectorstore.max_marginal_relevance_search(
                query, k=k, fetch_k=max(k, fk), lambda_mult=lam
            )
            q_vec = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
            scored_pairs: list[tuple[Document, float]] = []
            if docs:
                d_vecs = np.asarray(
                    self.embeddings.embed_documents([d.page_content for d in docs]),
                    dtype=np.float32,
                )
                sims = d_vecs @ q_vec
                for doc, sim in zip(docs, sims):
                    scored_pairs.append((doc, float(sim)))
        else:
            raw_pairs = self._vectorstore.similarity_search_with_score(query, k=k)
            scored_pairs = []
            for doc, raw_score in raw_pairs:
                # For normalized embeddings with IndexFlatIP, raw_score is cosine similarity in [-1, 1].
                # Clamp defensively to [0.0, 1.0] if floating point slightly exceeds 1.0.
                sim = float(max(0.0, min(1.0, raw_score)))
                scored_pairs.append((doc, sim))

        passages: list[RetrievedPassage] = []
        for doc, sim in scored_pairs:
            meta = DocumentChunkMetadata(
                source_file=str(doc.metadata.get("source_file", "unknown")),
                document_title=str(doc.metadata.get("document_title", "Safety Manual")),
                page_number=int(doc.metadata.get("page_number", 1)),
                chunk_id=str(doc.metadata.get("chunk_id", "unknown_chunk")),
                chunk_index=int(doc.metadata.get("chunk_index", 0)),
                char_start=int(doc.metadata.get("char_start", 0)),
                char_end=int(doc.metadata.get("char_end", len(doc.page_content))),
            )
            passages.append(
                RetrievedPassage(content=doc.page_content, score=round(sim, 4), metadata=meta)
            )
        return passages

    def _build_manifest(self, documents: list[Document]) -> dict[str, Any]:
        sources: dict[str, dict[str, Any]] = {}
        for doc in documents:
            src = str(doc.metadata.get("source_file", "unknown"))
            entry = sources.setdefault(
                src,
                {
                    "document_title": str(doc.metadata.get("document_title", src)),
                    "chunk_count": 0,
                    "pages": [],
                },
            )
            entry["chunk_count"] += 1
            page = int(doc.metadata.get("page_number", 1))
            if page not in entry["pages"]:
                entry["pages"].append(page)
                entry["pages"].sort()

        return {
            "embedding_model_id": self.embedding_model_id,
            "total_chunks": len(documents),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sources": sources,
        }
