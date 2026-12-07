"""LangChain v1 tool-calling safety inspection agent using create_agent."""

from __future__ import annotations

import time
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage

from src.agent.tools import AgentSessionContext, build_safety_tools
from src.config import AppSettings, load_settings
from src.llm.provider import build_chat_model
from src.rag.pipeline import SafetyRAGPipeline
from src.schemas import AgentResponse
from src.utils.exceptions import AgentExecutionError
from src.utils.logger import get_logger
from src.vision.ppe_detector import PPEDetector
from src.vlm.scene_analyzer import SceneAnalyzer

logger = get_logger("safety_copilot.safety_agent")

SAFETY_AGENT_SYSTEM_PROMPT = """You are the Multimodal Industrial Safety Inspection Copilot.
You assist safety engineers with visual inspection, PPE detection, scene interpretation,
safety manual lookup, and structured inspection report generation.

Available tools and when to use them:
1. `analyze_industrial_media`: Use first when given an image or video path to inspect resolution, FPS, frame count, and extract keyframes for videos.
2. `detect_ppe_objects`: Use when asked to detect workers, helmets, vests, gloves, boots, missing PPE, or equipment in an image/video.
3. `understand_visual_scene`: Use when asked to describe the industrial scene, answer visual questions about activities/hazards, or combine VLM context with YOLO detections.
4. `retrieve_safety_procedures`: Use when asked about OSHA regulations, safety rules, PPE standards, or procedures from safety manuals.
5. `generate_inspection_report`: Use when asked for a formal inspection report or comprehensive end-to-end safety assessment combining visual findings and manual references.

Strict Integrity Rules:
- Always pass exact file paths provided by the user into media tools without inventing filenames.
- Distinguish automated CV/VLM predictions from verified observations and OSHA manual citations.
- Never claim confirmed legal violations; present safety alerts as advisory recommendations requiring human inspector verification.
- Ground regulatory statements in `retrieve_safety_procedures` results with citations.
"""


class SafetyInspectionAgent:
    """Orchestrates the 5 multimodal safety tools using LangChain's create_agent."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        detector: PPEDetector | None = None,
        scene_analyzer: SceneAnalyzer | None = None,
        rag_pipeline: SafetyRAGPipeline | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._chat_model = chat_model or build_chat_model(self.settings)
        self.detector = detector or PPEDetector(settings=self.settings)
        self.scene_analyzer = scene_analyzer or SceneAnalyzer(settings=self.settings)
        self.rag_pipeline = rag_pipeline or SafetyRAGPipeline(
            settings=self.settings, chat_model=self._chat_model
        )
        self.context = AgentSessionContext(
            settings=self.settings,
            detector=self.detector,
            scene_analyzer=self.scene_analyzer,
            rag_pipeline=self.rag_pipeline,
        )
        self.tools = build_safety_tools(self.context)
        self._agent_graph: Any = None

    @property
    def chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            self._chat_model = build_chat_model(self.settings)
        return self._chat_model

    def _get_agent_graph(self) -> Any:
        if self._agent_graph is None:
            middleware = [
                ModelCallLimitMiddleware(
                    run_limit=self.settings.agent.max_iterations,
                    exit_behavior="end",
                )
            ]
            self._agent_graph = create_agent(
                model=self.chat_model,
                tools=self.tools,
                system_prompt=SAFETY_AGENT_SYSTEM_PROMPT,
                middleware=middleware,
            )
        return self._agent_graph

    def run(self, query: str, media_path: str | None = None) -> AgentResponse:
        """Execute a user request through the LangChain tool-calling agent."""
        if not query or not query.strip():
            raise AgentExecutionError("Agent query cannot be empty.")

        start = time.perf_counter()
        self.context.reset_run_state()

        user_message = query.strip()
        if media_path:
            user_message = (
                f"{user_message}\n\n"
                f"[Attached Media Path]: {media_path}"
            )

        try:
            graph = self._get_agent_graph()
            result = graph.invoke({"messages": [{"role": "user", "content": user_message}]})
            messages = result.get("messages", []) if isinstance(result, dict) else []

            final_text = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and str(msg.content).strip():
                    final_text = str(msg.content).strip()
                    break

            if not final_text and self.context.latest_report is not None:
                final_text = self.context.latest_report.executive_summary

            if not final_text:
                final_text = "Agent completed tool execution without generating a summary message."

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AgentResponse(
                query=query,
                final_answer=final_text,
                tool_traces=list(self.context.tool_traces),
                inspection_report=self.context.latest_report,
                total_latency_ms=round(elapsed_ms, 2),
                success=True,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.exception("Agent execution failed: %s", exc)
            return AgentResponse(
                query=query,
                final_answer=f"Agent execution failed: {exc}",
                tool_traces=list(self.context.tool_traces),
                inspection_report=self.context.latest_report,
                total_latency_ms=round(elapsed_ms, 2),
                success=False,
                error=str(exc),
            )
