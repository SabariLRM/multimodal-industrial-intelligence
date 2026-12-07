"""Five domain-specific LangChain tools for multimodal industrial safety inspection."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool

from src.config import AppSettings
from src.rag.pipeline import SafetyRAGPipeline
from src.schemas import (
    InspectionReport,
    MediaAnalysisResult,
    RAGResponse,
    SceneUnderstandingResult,
    ToolExecutionTrace,
)
from src.utils.logger import get_logger
from src.vision.media_processor import extract_video_frames, inspect_media_metadata
from src.vision.ppe_detector import PPEDetector
from src.vlm.scene_analyzer import SceneAnalyzer

logger = get_logger("safety_copilot.agent_tools")


@dataclass
class AgentSessionContext:
    """Shared state and service registry across tool calls within an agent run."""

    settings: AppSettings
    detector: PPEDetector
    scene_analyzer: SceneAnalyzer
    rag_pipeline: SafetyRAGPipeline
    tool_traces: list[ToolExecutionTrace] = field(default_factory=list)
    media_metadata_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    cv_cache: dict[str, MediaAnalysisResult] = field(default_factory=dict)
    vlm_cache: dict[str, SceneUnderstandingResult] = field(default_factory=dict)
    rag_cache: list[RAGResponse] = field(default_factory=list)
    latest_report: InspectionReport | None = None

    def reset_run_state(self) -> None:
        """Clear per-turn trace and latest report before a fresh agent query."""
        self.tool_traces = []
        self.latest_report = None

    def record_trace(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        status: str,
        output: str,
        latency_ms: float,
        error: str | None = None,
    ) -> None:
        self.tool_traces.append(
            ToolExecutionTrace(
                tool_name=tool_name,
                arguments=arguments,
                status="success" if status == "success" else "error",
                output_preview=output[:350],
                latency_ms=round(latency_ms, 2),
                error=error,
            )
        )


def build_safety_tools(ctx: AgentSessionContext) -> list[BaseTool]:
    """Construct the 5 LangChain tools bound to a shared AgentSessionContext."""

    @tool
    def analyze_industrial_media(media_path: str) -> str:
        """Analyze an industrial image or video file using OpenCV to verify format, resolution, FPS, frame count, and extract keyframes for videos.

        Args:
            media_path: Path to the local industrial image or video file.
        """
        start = time.perf_counter()
        args = {"media_path": media_path}
        try:
            path = Path(media_path)
            meta = inspect_media_metadata(path)
            if meta["media_type"] == "video":
                frames_dir = (
                    ctx.settings.resolve_path(ctx.settings.paths.outputs_dir)
                    / f"{path.stem}_inspection"
                    / "frames"
                )
                extracted = extract_video_frames(
                    path,
                    frames_dir,
                    sample_fps=ctx.settings.vision.video_sample_fps,
                    max_frames=ctx.settings.vision.max_video_frames,
                )
                meta["sampled_frames"] = len(extracted)
                meta["extracted_frame_paths"] = [e["frame_path"] for e in extracted]
            ctx.media_metadata_cache[str(path)] = meta
            out = json.dumps(meta, indent=2)
            ctx.record_trace("analyze_industrial_media", args, "success", out, (time.perf_counter() - start) * 1000.0)
            return out
        except Exception as exc:
            err = f"Media analysis error: {exc}"
            out = json.dumps({"status": "error", "error": err})
            ctx.record_trace("analyze_industrial_media", args, "error", out, (time.perf_counter() - start) * 1000.0, error=err)
            return out

    @tool
    def detect_ppe_objects(media_path: str, confidence_threshold: float = 0.35) -> str:
        """Detect workers, personal protective equipment (helmet, vest, gloves, boots, glasses, mask), missing-PPE candidates (no-helmet, no-vest), and equipment (forklift) in an image or video using YOLO.

        Args:
            media_path: Path to the local image or video file to inspect.
            confidence_threshold: Minimum YOLO confidence score between 0.1 and 0.95.
        """
        start = time.perf_counter()
        args = {"media_path": media_path, "confidence_threshold": confidence_threshold}
        try:
            conf = max(0.05, min(0.95, float(confidence_threshold)))
            result = ctx.detector.predict_media(media_path, conf=conf)
            ctx.cv_cache[str(Path(media_path))] = result
            payload = {
                "media_path": result.media_path,
                "media_type": result.media_type,
                "model_name": result.model_name,
                "sampled_frames": result.sampled_frames,
                "annotated_media_path": result.annotated_media_path,
                "total_detections": len(result.detections),
                "compliance_summary": result.compliance_summary.model_dump(),
                "top_detections": [
                    {
                        "label": d.label,
                        "category": d.category,
                        "confidence": d.confidence,
                        "frame_index": d.frame_index,
                    }
                    for d in result.detections[:20]
                ],
                "latency_ms": result.latency_ms,
            }
            out = json.dumps(payload, indent=2)
            ctx.record_trace("detect_ppe_objects", args, "success", out, (time.perf_counter() - start) * 1000.0)
            return out
        except Exception as exc:
            err = f"PPE detection error: {exc}"
            out = json.dumps({"status": "error", "error": err})
            ctx.record_trace("detect_ppe_objects", args, "error", out, (time.perf_counter() - start) * 1000.0, error=err)
            return out

    @tool
    def understand_visual_scene(
        media_path: str,
        question: str = "Describe the work environment, worker activities, visible PPE, and potential safety hazards.",
    ) -> str:
        """Use the Vision-Language Model (VLM) to understand the visual context of an industrial image or video keyframe, answer visual questions, and fuse insights with YOLO detections.

        Args:
            media_path: Path to the industrial image or video file.
            question: Visual question about the scene, worker activities, PPE, or hazards.
        """
        start = time.perf_counter()
        args = {"media_path": media_path, "question": question}
        try:
            key = str(Path(media_path))
            cv_res = ctx.cv_cache.get(key)
            scene_res = ctx.scene_analyzer.analyze_scene(
                media_path=media_path, question=question, cv_result=cv_res
            )
            ctx.vlm_cache[key] = scene_res
            out = json.dumps(scene_res.model_dump(), indent=2)
            ctx.record_trace("understand_visual_scene", args, "success", out, (time.perf_counter() - start) * 1000.0)
            return out
        except Exception as exc:
            err = f"VLM scene analysis error: {exc}"
            out = json.dumps({"status": "error", "error": err})
            ctx.record_trace("understand_visual_scene", args, "error", out, (time.perf_counter() - start) * 1000.0, error=err)
            return out

    @tool
    def retrieve_safety_procedures(query: str, top_k: int = 4) -> str:
        """Retrieve relevant safety rules, PPE standards, and compliance procedures from indexed OSHA and industrial safety manuals with page-level citations.

        Args:
            query: Natural-language safety policy or procedure query.
            top_k: Number of relevant manual passages to retrieve.
        """
        start = time.perf_counter()
        args = {"query": query, "top_k": top_k}
        try:
            k = max(1, min(10, int(top_k)))
            rag_res = ctx.rag_pipeline.answer(query=query, top_k=k)
            ctx.rag_cache.append(rag_res)
            payload = {
                "query": rag_res.query,
                "answer": rag_res.answer,
                "max_score": rag_res.max_score,
                "is_grounded": rag_res.is_grounded,
                "abstained": rag_res.abstained,
                "abstention_reason": rag_res.abstention_reason,
                "citations": [c.model_dump() for c in rag_res.citations],
                "latency_ms": rag_res.latency_ms,
            }
            out = json.dumps(payload, indent=2)
            ctx.record_trace("retrieve_safety_procedures", args, "success", out, (time.perf_counter() - start) * 1000.0)
            return out
        except Exception as exc:
            err = f"Safety manual retrieval error: {exc}"
            out = json.dumps({"status": "error", "error": err})
            ctx.record_trace("retrieve_safety_procedures", args, "error", out, (time.perf_counter() - start) * 1000.0, error=err)
            return out

    @tool
    def generate_inspection_report(
        inspector_query: str,
        media_path: str = "",
        include_rag_query: str = "",
    ) -> str:
        """Compile a structured, evidence-based safety inspection report combining verified media metadata, YOLO PPE predictions, VLM scene observations, and cited safety procedures.

        Args:
            inspector_query: Focus or objective of the safety inspection report.
            media_path: Optional path to the inspected image or video file.
            include_rag_query: Optional safety procedure topic to look up if not already retrieved.
        """
        start = time.perf_counter()
        args = {
            "inspector_query": inspector_query,
            "media_path": media_path,
            "include_rag_query": include_rag_query,
        }
        try:
            resolved_key = str(Path(media_path)) if media_path else ""
            cv_res = ctx.cv_cache.get(resolved_key) if resolved_key else (
                next(reversed(ctx.cv_cache.values()), None)
            )
            vlm_res = ctx.vlm_cache.get(resolved_key) if resolved_key else (
                next(reversed(ctx.vlm_cache.values()), None)
            )
            meta = ctx.media_metadata_cache.get(resolved_key)

            if media_path and cv_res is None and Path(media_path).exists():
                cv_res = ctx.detector.predict_media(media_path)
                ctx.cv_cache[resolved_key] = cv_res

            if include_rag_query and not ctx.rag_cache:
                rag_res = ctx.rag_pipeline.answer(include_rag_query)
                ctx.rag_cache.append(rag_res)

            verified_inputs: list[str] = []
            if meta:
                verified_inputs.append(
                    f"Media metadata verified via OpenCV: type={meta['media_type']}, "
                    f"dimensions={meta['width']}x{meta['height']}, frames={meta.get('frame_count', 1)}"
                )
            elif cv_res:
                verified_inputs.append(
                    f"Media analyzed: {cv_res.media_path} ({cv_res.media_type}, "
                    f"{cv_res.width}x{cv_res.height}, sampled_frames={cv_res.sampled_frames})"
                )
            verified_inputs.append(f"Inspector request: {inspector_query}")

            cv_predictions: list[str] = []
            if cv_res:
                comp = cv_res.compliance_summary
                cv_predictions.append(
                    f"YOLO model `{cv_res.model_name}` predicted {comp.workers_detected} worker(s), "
                    f"PPE items={comp.ppe_items_detected or 'none'}, "
                    f"missing-PPE candidates={comp.missing_ppe_candidates or 'none'}, "
                    f"equipment={comp.equipment_detected or 'none'}."
                )
                for det in cv_res.detections[:12]:
                    cv_predictions.append(
                        f"Detection `{det.label}` ({det.category}) conf={det.confidence:.2f} "
                        f"at frame={det.frame_index}"
                    )

            vlm_obs: list[str] = []
            if vlm_res:
                vlm_obs.append(f"Visual Summary: {vlm_res.visual_summary}")
                vlm_obs.append(f"VQA Assessment: {vlm_res.vqa_answer}")

            citations = []
            for rr in ctx.rag_cache:
                citations.extend(rr.citations)
            # Deduplicate citations by chunk_id
            unique_citations = list({c.chunk_id: c for c in citations}.values())

            recommendations: list[str] = []
            if cv_res:
                recommendations.extend(cv_res.compliance_summary.advisory_notes)
            if vlm_res:
                recommendations.extend(
                    [f for f in vlm_res.fused_advisory_findings if "[Verification Gate]" not in f]
                )
            if not recommendations:
                recommendations.append(
                    "Perform on-site physical verification of PPE compliance and site housekeeping."
                )
            recommendations.append(
                "Final determination requires sign-off by a qualified EHS / Safety Officer."
            )

            mean_conf = (
                round(sum(d.confidence for d in cv_res.detections) / len(cv_res.detections), 3)
                if cv_res and cv_res.detections
                else 0.0
            )
            max_rag_score = max((rr.max_score for rr in ctx.rag_cache), default=0.0)

            exec_parts: list[str] = []
            if cv_res:
                exec_parts.append(
                    f"Automated inspection analyzed `{Path(cv_res.media_path).name}` "
                    f"with {len(cv_res.detections)} total YOLO prediction(s)."
                )
            if vlm_res:
                exec_parts.append("Visual-language scene analysis was fused with detector outputs.")
            if unique_citations:
                exec_parts.append(
                    f"Retrieved {len(unique_citations)} supporting citation(s) from safety manuals."
                )
            if not exec_parts:
                exec_parts.append("Generated advisory inspection summary from available session context.")

            report_id = f"INSP-{uuid.uuid4().hex[:8].upper()}"
            report = InspectionReport(
                report_id=report_id,
                media_path=cv_res.media_path if cv_res else (media_path or None),
                inspector_query=inspector_query,
                executive_summary=" ".join(exec_parts),
                verified_inputs_and_metadata=verified_inputs,
                cv_predictions=cv_predictions,
                vlm_scene_observations=vlm_obs,
                regulatory_citations=unique_citations,
                advisory_recommendations=recommendations,
                confidence_overview={
                    "mean_cv_confidence": mean_conf,
                    "max_rag_similarity": round(max_rag_score, 4),
                    "cv_model": cv_res.model_name if cv_res else "not_run",
                    "vlm_model": vlm_res.model_id if vlm_res else "not_run",
                },
            )
            ctx.latest_report = report

            out_dir = ctx.settings.resolve_path(ctx.settings.paths.outputs_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            md_path = out_dir / f"{report_id}.md"
            json_path = out_dir / f"{report_id}.json"
            md_path.write_text(report.to_markdown(), encoding="utf-8")
            json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

            out = json.dumps(
                {
                    "report_id": report_id,
                    "markdown_path": str(md_path),
                    "json_path": str(json_path),
                    "report": report.model_dump(),
                },
                indent=2,
            )
            ctx.record_trace("generate_inspection_report", args, "success", out, (time.perf_counter() - start) * 1000.0)
            return out
        except Exception as exc:
            err = f"Report generation error: {exc}"
            out = json.dumps({"status": "error", "error": err})
            ctx.record_trace("generate_inspection_report", args, "error", out, (time.perf_counter() - start) * 1000.0, error=err)
            return out

    return [
        analyze_industrial_media,
        detect_ppe_objects,
        understand_visual_scene,
        retrieve_safety_procedures,
        generate_inspection_report,
    ]
