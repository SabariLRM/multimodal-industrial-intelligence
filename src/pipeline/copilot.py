"""Unified Industrial Safety Inspection Copilot application facade."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from src.agent.safety_agent import SafetyInspectionAgent
from src.config import AppSettings, load_settings, resolve_device
from src.llm.provider import build_chat_model
from src.rag.pipeline import SafetyRAGPipeline
from src.schemas import (
    AgentResponse,
    InspectionReport,
    MediaAnalysisResult,
    RAGResponse,
    SceneUnderstandingResult,
)
from src.utils.logger import get_logger, setup_logger
from src.vision.ppe_detector import PPEDetector
from src.vlm.scene_analyzer import SceneAnalyzer

logger = get_logger("safety_copilot.pipeline")


class IndustrialSafetyCopilot:
    """Single entry point connecting CV, VLM, NLP ingestion, RAG, and LangChain Agent."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        setup_logger("safety_copilot", level=self.settings.log_level)
        self.device = resolve_device(self.settings.device)
        self._chat_model = chat_model or build_chat_model(self.settings)

        self.detector = PPEDetector(settings=self.settings)
        self.scene_analyzer = SceneAnalyzer(settings=self.settings)
        self.rag_pipeline = SafetyRAGPipeline(
            settings=self.settings, chat_model=self._chat_model
        )
        self.agent = SafetyInspectionAgent(
            settings=self.settings,
            detector=self.detector,
            scene_analyzer=self.scene_analyzer,
            rag_pipeline=self.rag_pipeline,
            chat_model=self._chat_model,
        )

    def get_system_status(self) -> dict[str, Any]:
        """Return health and readiness metadata for UI dashboard and diagnostics."""
        manifest = self.rag_pipeline.vector_store.get_manifest()
        return {
            "app_name": self.settings.app.name,
            "version": self.settings.app.version,
            "device": self.device,
            "yolo_weights": self.detector.weights_path,
            "yolo_supports_core_ppe": self.detector.class_audit["supports_core_ppe"],
            "yolo_classes": len(self.detector.class_audit["class_names"]),
            "vlm_backend": f"{self.settings.vlm.backend}:{self.settings.vlm.model_id}",
            "llm_backend": f"{self.settings.llm.backend}:{self.settings.llm.model_id}",
            "embedding_model": self.settings.rag.embedding_model_id,
            "vector_store_ready": self.rag_pipeline.vector_store.is_persisted,
            "indexed_chunks": manifest.get("total_chunks", 0),
            "indexed_documents": len(manifest.get("sources", {})),
        }

    def inspect_media(
        self,
        media_path: Path | str,
        conf: float | None = None,
    ) -> MediaAnalysisResult:
        """Run OpenCV preprocessing + YOLO PPE object detection on an image or video."""
        return self.detector.predict_media(media_path, conf=conf)

    def ask_visual_question(
        self,
        media_path: Path | str,
        question: str,
        cv_result: MediaAnalysisResult | None = None,
    ) -> SceneUnderstandingResult:
        """Run VLM visual understanding and fuse it with YOLO object detections."""
        cv_res = cv_result or self.inspect_media(media_path)
        return self.scene_analyzer.analyze_scene(
            media_path=media_path, question=question, cv_result=cv_res
        )

    def query_safety_manuals(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        search_type: str | None = None,
    ) -> RAGResponse:
        """Answer a regulatory or procedure question grounded in indexed safety manuals."""
        return self.rag_pipeline.answer(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            search_type=search_type,  # type: ignore[arg-type]
        )

    def run_agent(self, query: str, media_path: str | None = None) -> AgentResponse:
        """Delegate an open-ended safety request to the LangChain tool-calling agent."""
        return self.agent.run(query=query, media_path=media_path)

    def run_full_inspection(
        self,
        media_path: Path | str,
        inspector_question: str = "Inspect workers for PPE compliance, site hazards, and applicable OSHA procedures.",
        run_vlm: bool = True,
        rag_query: str | None = None,
        conf: float | None = None,
    ) -> dict[str, Any]:
        """Execute a deterministic end-to-end multimodal pipeline returning report and all stage outputs."""
        start = time.perf_counter()
        cv_result = self.inspect_media(media_path, conf=conf)

        vlm_result: SceneUnderstandingResult | None = None
        if run_vlm:
            vlm_result = self.scene_analyzer.analyze_scene(
                media_path=media_path, question=inspector_question, cv_result=cv_result
            )

        effective_rag_query = rag_query or _derive_rag_query_from_cv(cv_result, inspector_question)
        rag_result = self.query_safety_manuals(effective_rag_query)

        report_id = f"INSP-{uuid.uuid4().hex[:8].upper()}"
        verified_inputs = [
            f"Media file: {cv_result.media_path} ({cv_result.media_type}, {cv_result.width}x{cv_result.height})",
            f"Sampled frames: {cv_result.sampled_frames} of {cv_result.frame_count}",
            f"Inspector focus: {inspector_question}",
        ]
        cv_predictions = [
            f"Model `{cv_result.model_name}` detected {cv_result.compliance_summary.workers_detected} worker(s), "
            f"PPE={cv_result.compliance_summary.ppe_items_detected or 'none'}, "
            f"missing-PPE candidates={cv_result.compliance_summary.missing_ppe_candidates or 'none'}, "
            f"equipment={cv_result.compliance_summary.equipment_detected or 'none'}."
        ]
        for det in cv_result.detections[:15]:
            cv_predictions.append(
                f"{det.label} ({det.category}) conf={det.confidence:.2f} frame={det.frame_index}"
            )

        vlm_obs: list[str] = []
        if vlm_result:
            vlm_obs = [
                f"Scene Summary: {vlm_result.visual_summary}",
                f"Visual Q&A: {vlm_result.vqa_answer}",
            ]

        recommendations = list(cv_result.compliance_summary.advisory_notes)
        if vlm_result:
            recommendations.extend(
                [f for f in vlm_result.fused_advisory_findings if "[Verification Gate]" not in f]
            )
        recommendations.append(
            "Human EHS verification required before recording formal safety compliance outcomes."
        )

        mean_conf = (
            round(sum(d.confidence for d in cv_result.detections) / len(cv_result.detections), 3)
            if cv_result.detections
            else 0.0
        )

        report = InspectionReport(
            report_id=report_id,
            media_path=str(media_path),
            inspector_query=inspector_question,
            executive_summary=(
                f"Completed multimodal inspection of `{Path(media_path).name}` "
                f"({len(cv_result.detections)} YOLO prediction(s), "
                f"{len(rag_result.citations)} manual citation(s))."
            ),
            verified_inputs_and_metadata=verified_inputs,
            cv_predictions=cv_predictions,
            vlm_scene_observations=vlm_obs,
            regulatory_citations=rag_result.citations,
            advisory_recommendations=recommendations,
            confidence_overview={
                "mean_cv_confidence": mean_conf,
                "max_rag_similarity": rag_result.max_score,
                "cv_latency_ms": cv_result.latency_ms,
                "vlm_latency_ms": vlm_result.latency_ms if vlm_result else 0.0,
                "rag_latency_ms": rag_result.latency_ms,
                "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
            },
        )

        out_dir = self.settings.resolve_path(self.settings.paths.outputs_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{report_id}.md").write_text(report.to_markdown(), encoding="utf-8")
        (out_dir / f"{report_id}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

        return {
            "cv_result": cv_result,
            "vlm_result": vlm_result,
            "rag_result": rag_result,
            "report": report,
        }


def _derive_rag_query_from_cv(cv_result: MediaAnalysisResult, fallback_question: str) -> str:
    """Build a targeted OSHA/safety manual query from detected PPE gaps or equipment."""
    topics: list[str] = []
    comp = cv_result.compliance_summary
    if "no-helmet" in comp.missing_ppe_candidates or (
        comp.workers_detected > 0 and "helmet" not in comp.ppe_items_detected
    ):
        topics.append("hard hat head protection requirements")
    if "no-vest" in comp.missing_ppe_candidates or (
        comp.workers_detected > 0 and "vest" not in comp.ppe_items_detected
    ):
        topics.append("high-visibility safety vest traffic apparel")
    if "forklift" in comp.equipment_detected:
        topics.append("powered industrial truck forklift pedestrian safety")
    if not topics:
        return f"personal protective equipment employer hazard assessment {fallback_question}"
    return "OSHA PPE safety requirements for " + ", ".join(topics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Industrial Safety Inspection Copilot CLI.")
    parser.add_argument("--media", type=str, help="Path to image or video to inspect")
    parser.add_argument("--query", type=str, default="Inspect PPE compliance and safety hazards.")
    parser.add_argument("--mode", choices=["full", "agent", "rag"], default="full")
    args = parser.parse_args()

    copilot = IndustrialSafetyCopilot()
    if args.mode == "rag":
        res = copilot.query_safety_manuals(args.query)
        print(res.model_dump_json(indent=2))
    elif args.mode == "agent":
        res = copilot.run_agent(args.query, media_path=args.media)
        print(res.model_dump_json(indent=2))
    else:
        if not args.media:
            raise SystemExit("--media is required for --mode full")
        res = copilot.run_full_inspection(args.media, inspector_question=args.query)
        print(res["report"].to_markdown())


if __name__ == "__main__":
    main()
