"""Typed Pydantic schemas shared across CV, VLM, NLP, RAG, Agent, and UI layers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    category: Literal["person", "ppe_present", "ppe_missing", "equipment", "other"] = "other"
    frame_index: int = 0
    timestamp_sec: float = 0.0


class PPEComplianceSummary(BaseModel):
    workers_detected: int = 0
    ppe_items_detected: dict[str, int] = Field(default_factory=dict)
    missing_ppe_candidates: dict[str, int] = Field(default_factory=dict)
    equipment_detected: dict[str, int] = Field(default_factory=dict)
    requires_human_verification: bool = True
    advisory_notes: list[str] = Field(default_factory=list)


class MediaAnalysisResult(BaseModel):
    media_path: str
    media_type: Literal["image", "video"]
    width: int
    height: int
    fps: float = 0.0
    frame_count: int = 1
    sampled_frames: int = 1
    extracted_frame_paths: list[str] = Field(default_factory=list)
    annotated_media_path: str | None = None
    detections: list[Detection] = Field(default_factory=list)
    compliance_summary: PPEComplianceSummary = Field(default_factory=PPEComplianceSummary)
    model_name: str = ""
    latency_ms: float = 0.0


class SceneUnderstandingResult(BaseModel):
    media_path: str
    question: str
    visual_summary: str
    vqa_answer: str
    verified_cv_detections: list[str] = Field(default_factory=list)
    vlm_visual_observations: list[str] = Field(default_factory=list)
    fused_advisory_findings: list[str] = Field(default_factory=list)
    model_id: str = ""
    latency_ms: float = 0.0
    disclaimer: str = (
        "Visual scene interpretations and PPE inferences are AI-assisted predictions "
        "requiring verification by a qualified human safety inspector."
    )


class DocumentChunkMetadata(BaseModel):
    source_file: str
    document_title: str
    page_number: int
    chunk_id: str
    chunk_index: int
    char_start: int = 0
    char_end: int = 0


class RetrievedPassage(BaseModel):
    content: str
    score: float
    metadata: DocumentChunkMetadata


class Citation(BaseModel):
    source_file: str
    document_title: str
    page_number: int
    chunk_id: str
    score: float
    excerpt: str


class RAGResponse(BaseModel):
    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_passages: list[RetrievedPassage] = Field(default_factory=list)
    max_score: float = 0.0
    is_grounded: bool = False
    abstained: bool = False
    abstention_reason: str | None = None
    latency_ms: float = 0.0


class ToolExecutionTrace(BaseModel):
    tool_name: str
    arguments: dict = Field(default_factory=dict)
    status: Literal["success", "error"] = "success"
    output_preview: str = ""
    latency_ms: float = 0.0
    error: str | None = None


class InspectionReport(BaseModel):
    report_id: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    media_path: str | None = None
    inspector_query: str = ""
    executive_summary: str
    verified_inputs_and_metadata: list[str] = Field(default_factory=list)
    cv_predictions: list[str] = Field(default_factory=list)
    vlm_scene_observations: list[str] = Field(default_factory=list)
    regulatory_citations: list[Citation] = Field(default_factory=list)
    advisory_recommendations: list[str] = Field(default_factory=list)
    confidence_overview: dict[str, float | str] = Field(default_factory=dict)
    human_verification_required: bool = True
    disclaimer: str = (
        "All PPE detections, scene observations, and hazard assessments are "
        "AI-generated advisory recommendations requiring physical or human verification "
        "by an authorized safety officer before compliance action."
    )

    def to_markdown(self) -> str:
        """Render the inspection report as structured Markdown."""
        lines = [
            f"# Safety Inspection Report (`{self.report_id}`)",
            f"- **Generated (UTC):** {self.created_at}",
            f"- **Media Analyzed:** `{self.media_path or 'N/A'}`",
            f"- **Human Verification Required:** `{self.human_verification_required}`",
            "",
            f"> **Advisory Notice:** {self.disclaimer}",
            "",
            "## 1. Executive Summary",
            self.executive_summary,
            "",
            "## 2. Verified Inputs & System Metadata",
        ]
        lines.extend([f"- {item}" for item in self.verified_inputs_and_metadata] or ["- None recorded."])
        lines.extend(["", "## 3. Computer Vision Predictions (YOLO PPE Detector)"])
        lines.extend([f"- {item}" for item in self.cv_predictions] or ["- No CV detections recorded."])
        lines.extend(["", "## 4. Vision-Language Scene Observations (VLM)"])
        lines.extend([f"- {item}" for item in self.vlm_scene_observations] or ["- No VLM observations recorded."])
        lines.extend(["", "## 5. Referenced Safety Procedures & Regulations (RAG Citations)"])
        if self.regulatory_citations:
            for c in self.regulatory_citations:
                lines.append(
                    f"- **{c.document_title}** (`{c.source_file}`, p. {c.page_number}, "
                    f"similarity={c.score:.3f}): \"{c.excerpt}\""
                )
        else:
            lines.append("- No relevant safety document citations retrieved.")
        lines.extend(["", "## 6. Advisory Safety Recommendations (Requires Human Verification)"])
        lines.extend([f"- {item}" for item in self.advisory_recommendations] or ["- Conduct manual site walk-through."])
        lines.extend(["", "## 7. Confidence Overview"])
        for k, v in self.confidence_overview.items():
            lines.append(f"- **{k}:** {v}")
        return "\n".join(lines)


class AgentResponse(BaseModel):
    query: str
    final_answer: str
    tool_traces: list[ToolExecutionTrace] = Field(default_factory=list)
    inspection_report: InspectionReport | None = None
    total_latency_ms: float = 0.0
    success: bool = True
    error: str | None = None
