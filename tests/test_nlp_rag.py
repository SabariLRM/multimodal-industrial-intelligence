"""Unit tests for NLP document cleaning, chunking, and RAG abstention logic."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.nlp.document_processor import SafetyDocumentProcessor, clean_extracted_text
from src.rag.pipeline import SafetyRAGPipeline
from src.rag.vector_store import SafetyVectorStore


def test_clean_extracted_text_rejoins_hyphens_and_strips_page_numbers() -> None:
    raw = "Head protec-\ntion is mandatory.\n\n12\n\nPage 3 of 10\nWear safety glasses."
    cleaned = clean_extracted_text(raw)
    assert "protection is mandatory." in cleaned
    assert "\n12\n" not in cleaned
    assert "Page 3 of 10" not in cleaned
    assert "Wear safety glasses." in cleaned


def test_pdf_chunking_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_sop.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Section 1: Hard hats must meet ANSI Z89.1 impact resistance criteria in Zone A.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Section 2: High-visibility Class 2 safety vests are required near forklifts.")
    doc.save(str(pdf_path))
    doc.close()

    processor = SafetyDocumentProcessor(chunk_size=200, chunk_overlap=20, min_chunk_chars=20)
    chunks = processor.process_file(pdf_path)
    assert len(chunks) == 2
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[1].metadata["page_number"] == 2
    assert chunks[0].metadata["source_file"] == "sample_sop.pdf"


def test_rag_pipeline_citations_and_hallucination_abstention(tmp_path: Path) -> None:
    manual = tmp_path / "factory_sop.txt"
    manual.write_text(
        "Head Protection Policy: Workers in Crane Bay 4 must wear ANSI Z89.1 Type I hard hats "
        "and high-visibility reflective vests at all times.\n\n"
        "Eye Protection Policy: Safety goggles are mandatory during grinding and cutting.",
        encoding="utf-8",
    )

    processor = SafetyDocumentProcessor(chunk_size=300, chunk_overlap=40, min_chunk_chars=20)
    docs = processor.process_file(manual)

    store = SafetyVectorStore(index_dir=tmp_path / "faiss_idx")
    store.build_from_documents(docs, save=True)

    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="Workers in Crane Bay 4 must wear ANSI Z89.1 Type I hard hats [factory_sop.txt, p. 1]."
                )
            ]
        )
    )
    rag = SafetyRAGPipeline(vector_store=store, chat_model=fake_llm)

    ok_res = rag.answer("What head protection is required in Crane Bay 4?", top_k=2, score_threshold=0.25)
    assert ok_res.abstained is False
    assert ok_res.is_grounded is True
    assert len(ok_res.citations) >= 1
    assert ok_res.citations[0].page_number == 1

    # Unrelated query with high threshold triggers hallucination abstention guard
    abstain_res = rag.answer(
        "What is the planetary orbital velocity of Neptune?",
        top_k=2,
        score_threshold=0.75,
    )
    assert abstain_res.abstained is True
    assert abstain_res.is_grounded is False
    assert abstain_res.citations == []
