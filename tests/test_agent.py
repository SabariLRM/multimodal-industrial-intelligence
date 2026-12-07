"""Unit tests for LangChain tool-calling agent orchestration and tool tracing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable

from src.agent.safety_agent import SafetyInspectionAgent
from src.config import load_settings
from src.llm.provider import parse_qwen_tool_calls
from src.nlp.document_processor import SafetyDocumentProcessor
from src.rag.pipeline import SafetyRAGPipeline
from src.rag.vector_store import SafetyVectorStore
from src.schemas import BoundingBox, Detection, MediaAnalysisResult, PPEComplianceSummary, SceneUnderstandingResult


class _ScriptedToolCallingChatModel(BaseChatModel):
    """Deterministic chat model emitting one tool call followed by a final summary."""

    media_path: str

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-caller"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[Any, AIMessage]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # First turn: request detect_ppe_objects; subsequent turn: request report; third: final text
        tool_msgs = [m for m in messages if m.type == "tool"]
        if len(tool_msgs) == 0:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "detect_ppe_objects",
                        "args": {"media_path": self.media_path, "confidence_threshold": 0.35},
                        "id": "call_step1",
                        "type": "tool_call",
                    }
                ],
            )
        elif len(tool_msgs) == 1:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "generate_inspection_report",
                        "args": {
                            "inspector_query": "Inspect PPE compliance",
                            "media_path": self.media_path,
                            "include_rag_query": "hard hat requirements",
                        },
                        "id": "call_step2",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            msg = AIMessage(
                content="Inspection complete. One worker and one helmet were predicted; human verification is required."
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


class _StubDetector:
    weights_path = "stub_ppe.pt"
    class_audit = {"supports_core_ppe": True, "class_names": {0: "helmet", 10: "person"}}

    def predict_media(self, media_path: Path | str, conf: float | None = None) -> MediaAnalysisResult:
        return MediaAnalysisResult(
            media_path=str(media_path),
            media_type="image",
            width=320,
            height=240,
            detections=[
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=BoundingBox(x1=10, y1=10, x2=100, y2=200),
                    category="person",
                ),
                Detection(
                    label="helmet",
                    confidence=0.88,
                    bbox=BoundingBox(x1=30, y1=12, x2=70, y2=45),
                    category="ppe_present",
                ),
            ],
            compliance_summary=PPEComplianceSummary(
                workers_detected=1,
                ppe_items_detected={"helmet": 1},
            ),
            model_name="stub_ppe.pt",
            latency_ms=5.0,
        )


class _StubSceneAnalyzer:
    def analyze_scene(self, media_path: Path | str, question: str = "", cv_result: Any = None) -> SceneUnderstandingResult:
        return SceneUnderstandingResult(
            media_path=str(media_path),
            question=question,
            visual_summary="Worker wearing hard hat inside warehouse.",
            vqa_answer="Hard hat appears present.",
            model_id="stub-vlm",
        )


def test_parse_qwen_tool_calls() -> None:
    raw = '<tool_call>\n{"name": "retrieve_safety_procedures", "arguments": {"query": "hard hats", "top_k": 3}}\n</tool_call>'
    clean, calls = parse_qwen_tool_calls(raw)
    assert clean == ""
    assert len(calls) == 1
    assert calls[0]["name"] == "retrieve_safety_procedures"
    assert calls[0]["args"] == {"query": "hard hats", "top_k": 3}


def test_agent_executes_tools_and_builds_report(tmp_path: Path) -> None:
    img = tmp_path / "worker.jpg"
    cv2.imwrite(str(img), np.zeros((240, 320, 3), dtype=np.uint8))

    manual = tmp_path / "sop.txt"
    manual.write_text("OSHA 1910.135 requires protective helmets where falling object hazards exist.", encoding="utf-8")
    docs = SafetyDocumentProcessor(chunk_size=300, chunk_overlap=30, min_chunk_chars=20).process_file(manual)
    store = SafetyVectorStore(index_dir=tmp_path / "faiss")
    store.build_from_documents(docs, save=True)

    chat_model = _ScriptedToolCallingChatModel(media_path=str(img))
    rag = SafetyRAGPipeline(settings=load_settings(), vector_store=store, chat_model=chat_model)

    agent = SafetyInspectionAgent(
        settings=load_settings(),
        detector=_StubDetector(),  # type: ignore[arg-type]
        scene_analyzer=_StubSceneAnalyzer(),  # type: ignore[arg-type]
        rag_pipeline=rag,
        chat_model=chat_model,
    )
    response = agent.run("Inspect this worker image and generate a safety report.", media_path=str(img))
    assert response.success is True
    assert [t.tool_name for t in response.tool_traces] == [
        "detect_ppe_objects",
        "generate_inspection_report",
    ]
    assert response.inspection_report is not None
    assert response.inspection_report.human_verification_required is True
    assert len(json.loads(response.inspection_report.model_dump_json())["cv_predictions"]) >= 1
