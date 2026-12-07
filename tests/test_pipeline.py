"""Integration tests for the unified IndustrialSafetyCopilot facade."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.config import load_settings
from src.nlp.document_processor import SafetyDocumentProcessor
from src.pipeline.copilot import IndustrialSafetyCopilot
from src.rag.vector_store import SafetyVectorStore


def test_full_inspection_pipeline_with_stubbed_models(tmp_path: Path, monkeypatch) -> None:
    img = tmp_path / "bay.jpg"
    cv2.imwrite(str(img), np.full((320, 480, 3), 90, dtype=np.uint8))

    manual = tmp_path / "osha_ref.txt"
    manual.write_text(
        "Head protection must be worn whenever workers are exposed to overhead hazards.",
        encoding="utf-8",
    )
    docs = SafetyDocumentProcessor(chunk_size=250, chunk_overlap=20, min_chunk_chars=20).process_file(manual)
    store = SafetyVectorStore(index_dir=tmp_path / "faiss_test")
    store.build_from_documents(docs, save=True)

    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="Hard hats are required for overhead hazards [osha_ref.txt, p. 1].")])
    )
    copilot = IndustrialSafetyCopilot(settings=load_settings(), chat_model=fake_llm)
    copilot.rag_pipeline.vector_store = store

    monkeypatch.setattr(
        copilot.scene_analyzer,
        "ask_image",
        lambda path, prompt: "Industrial bay with a worker standing near storage racks.",
    )

    out = copilot.run_full_inspection(img, inspector_question="Check head protection compliance.", run_vlm=True)
    assert out["report"].report_id.startswith("INSP-")
    assert out["report"].human_verification_required is True
    assert out["vlm_result"] is not None
    assert out["rag_result"].is_grounded is True
