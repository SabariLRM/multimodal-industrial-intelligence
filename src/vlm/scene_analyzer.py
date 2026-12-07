"""VLM integration for contextual industrial scene understanding, VQA, and CV-VLM fusion."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import requests
import torch
from PIL import Image

from src.config import AppSettings, load_settings, resolve_device
from src.schemas import MediaAnalysisResult, SceneUnderstandingResult
from src.utils.exceptions import VLMError
from src.utils.logger import get_logger
from src.vision.media_processor import resize_aspect_preserving

logger = get_logger("safety_copilot.scene_analyzer")
_HF_VLM_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


class SceneAnalyzer:
    """Multimodal VLM analyzer combining contextual scene descriptions with YOLO detections."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or load_settings()
        self.backend = self.settings.vlm.backend.lower().strip()
        self.model_id = self.settings.vlm.model_id
        self.device = resolve_device(self.settings.device)
        self._processor: Any = None
        self._model: Any = None

    def _ensure_hf_model_loaded(self) -> None:
        """Lazily load local Hugging Face VLM processor and model."""
        if self._model is not None and self._processor is not None:
            return
        cache_key = (self.model_id, self.device)
        if cache_key in _HF_VLM_CACHE:
            self._processor, self._model = _HF_VLM_CACHE[cache_key]
            return

        from transformers import AutoModelForImageTextToText, AutoProcessor

        logger.info("Loading local VLM %s on device=%s ...", self.model_id, self.device)
        dtype = torch.bfloat16 if self.device in {"mps", "cuda"} else torch.float32
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
            self._model.to(self.device)
            self._model.eval()
            _HF_VLM_CACHE[cache_key] = (self._processor, self._model)
        except Exception as exc:
            raise VLMError(f"Failed to load VLM {self.model_id!r}: {exc}") from exc

    def _prepare_pil_image(self, image_path: Path) -> Image.Image:
        """Load and resize an image safely before passing to a VLM."""
        if not image_path.exists():
            raise VLMError(f"Image not found for VLM analysis: {image_path}")
        import cv2

        bgr = cv2.imread(str(image_path))
        if bgr is None or bgr.size == 0:
            raise VLMError(f"Unreadable image for VLM analysis: {image_path}")
        resized = resize_aspect_preserving(bgr, max_dim=768)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def _generate_hf_local(self, image_path: Path, prompt_text: str) -> str:
        """Run local VLM inference using Hugging Face Transformers AutoModelForImageTextToText."""
        self._ensure_hf_model_loaded()
        pil_img = self._prepare_pil_image(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        try:
            formatted_prompt = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=formatted_prompt,
                images=[pil_img],
                return_tensors="pt",
            ).to(self.device)

            use_sampling = self.settings.vlm.temperature > 0.2
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.settings.vlm.max_new_tokens,
                "do_sample": use_sampling,
            }
            if use_sampling:
                gen_kwargs["temperature"] = self.settings.vlm.temperature

            with torch.no_grad():
                generated_ids = self._model.generate(**inputs, **gen_kwargs)

            prompt_len = inputs["input_ids"].shape[1]
            decoded = self._processor.batch_decode(
                generated_ids[:, prompt_len:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return decoded[0].strip() if decoded else ""
        except Exception as exc:
            raise VLMError(f"Local VLM generation failed: {exc}") from exc

    def _generate_ollama(self, image_path: Path, prompt_text: str) -> str:
        """Run VLM inference against a local Ollama server."""
        raw_bytes = image_path.read_bytes()
        img_b64 = base64.b64encode(raw_bytes).decode("utf-8")
        url = f"{self.settings.llm.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.settings.llm.ollama_vlm_model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt_text, "images": [img_b64]}],
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("message", {}).get("content", "")).strip()
        except Exception as exc:
            raise VLMError(f"Ollama VLM request failed ({url}): {exc}") from exc

    def _generate_openai_compatible(self, image_path: Path, prompt_text: str) -> str:
        """Run VLM inference using an OpenAI-compatible multimodal chat endpoint."""
        api_key = self.settings.llm.openai_api_key
        if not api_key:
            raise VLMError("OPENAI_API_KEY is required when VLM_BACKEND=openai_compatible.")
        raw_bytes = image_path.read_bytes()
        img_b64 = base64.b64encode(raw_bytes).decode("utf-8")
        ext = image_path.suffix.lower().lstrip(".") or "jpeg"
        url = f"{self.settings.llm.openai_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.settings.llm.openai_vlm_model,
            "temperature": self.settings.vlm.temperature,
            "max_tokens": self.settings.vlm.max_new_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/{ext};base64,{img_b64}"},
                        },
                    ],
                }
            ],
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception as exc:
            raise VLMError(f"OpenAI-compatible VLM request failed: {exc}") from exc

    def ask_image(self, image_path: Path | str, prompt: str) -> str:
        """Dispatch visual prompt to the configured VLM backend."""
        path = Path(image_path)
        if self.backend == "huggingface_local":
            return self._generate_hf_local(path, prompt)
        if self.backend == "ollama":
            return self._generate_ollama(path, prompt)
        if self.backend == "openai_compatible":
            return self._generate_openai_compatible(path, prompt)
        raise VLMError(f"Unsupported VLM backend: {self.backend!r}")

    def analyze_scene(
        self,
        media_path: Path | str,
        question: str = "Describe the work environment, worker activities, visible PPE, and any potential safety hazards.",
        cv_result: MediaAnalysisResult | None = None,
    ) -> SceneUnderstandingResult:
        """Analyze an industrial image (or primary video keyframe) and fuse VLM insights with CV detections."""
        start = time.perf_counter()
        target_path = Path(media_path)

        # If video analysis already extracted keyframes, inspect the highest-activity keyframe.
        if cv_result is not None and cv_result.media_type == "video" and cv_result.extracted_frame_paths:
            frame_counts: dict[int, int] = {}
            for det in cv_result.detections:
                frame_counts[det.frame_index] = frame_counts.get(det.frame_index, 0) + 1
            best_idx = 0
            if frame_counts and cv_result.extracted_frame_paths:
                # Pick first frame matching highest detection count if aligned
                best_frame_num = max(frame_counts, key=lambda k: frame_counts[k])
                for i, p in enumerate(cv_result.extracted_frame_paths):
                    if f"frame_{best_frame_num}" in Path(p).name:
                        best_idx = i
                        break
            target_path = Path(cv_result.extracted_frame_paths[best_idx])

        cv_context_lines = _format_cv_detections_for_prompt(cv_result)
        cv_hint = _summarize_cv_for_vlm_hint(cv_result)

        summary_prompt = (
            "Describe this workplace image concisely, including the industrial environment, "
            "workers and their activities, visible personal protective equipment, and any machinery or potential hazards."
        )
        visual_summary = self.ask_image(target_path, summary_prompt)

        vqa_prompt = (
            f"Question: {question}\n"
            f"Context hint from automated detector (unverified): {cv_hint}\n"
            "Answer in 2-4 factual sentences based strictly on what you directly observe in the image, "
            "noting any uncertainty or occlusion."
        )
        vqa_answer = self.ask_image(target_path, vqa_prompt)

        fused_findings = _fuse_cv_and_vlm_findings(
            cv_result=cv_result,
            visual_summary=visual_summary,
            vqa_answer=vqa_answer,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        active_model_id = (
            self.model_id
            if self.backend == "huggingface_local"
            else (
                self.settings.llm.ollama_vlm_model
                if self.backend == "ollama"
                else self.settings.llm.openai_vlm_model
            )
        )

        return SceneUnderstandingResult(
            media_path=str(target_path),
            question=question,
            visual_summary=visual_summary,
            vqa_answer=vqa_answer,
            verified_cv_detections=cv_context_lines,
            vlm_visual_observations=[
                f"[VLM Visual Summary]: {visual_summary}",
                f"[VLM VQA Response]: {vqa_answer}",
            ],
            fused_advisory_findings=fused_findings,
            model_id=f"{self.backend}:{active_model_id}",
            latency_ms=round(elapsed_ms, 2),
        )


def _summarize_cv_for_vlm_hint(cv_result: MediaAnalysisResult | None) -> str:
    """Create a compact single-line summary of YOLO predictions for VLM prompting."""
    if cv_result is None:
        return "no YOLO detections provided."
    comp = cv_result.compliance_summary
    return (
        f"workers={comp.workers_detected}, PPE={comp.ppe_items_detected or 'none'}, "
        f"missing_candidates={comp.missing_ppe_candidates or 'none'}, "
        f"equipment={comp.equipment_detected or 'none'}."
    )


def _format_cv_detections_for_prompt(cv_result: MediaAnalysisResult | None) -> list[str]:
    """Convert structured YOLO detections into readable confidence-annotated strings."""
    if cv_result is None or not cv_result.detections:
        return []
    lines: list[str] = []
    for det in cv_result.detections[:30]:
        lines.append(
            f"[YOLO Prediction] class={det.label} (category={det.category}, "
            f"conf={det.confidence:.2f}, frame={det.frame_index}, "
            f"bbox=[{det.bbox.x1:.0f},{det.bbox.y1:.0f},{det.bbox.x2:.0f},{det.bbox.y2:.0f}])"
        )
    if len(cv_result.detections) > 30:
        lines.append(f"... plus {len(cv_result.detections) - 30} additional detection(s).")
    return lines


def _fuse_cv_and_vlm_findings(
    cv_result: MediaAnalysisResult | None,
    visual_summary: str,
    vqa_answer: str,
) -> list[str]:
    """Cross-check CV predictions against VLM observations while preserving provenance."""
    findings: list[str] = []
    if cv_result is not None:
        comp = cv_result.compliance_summary
        findings.append(
            f"[CV Prediction Summary] Workers={comp.workers_detected}, "
            f"PPE Detected={comp.ppe_items_detected or 'None'}, "
            f"Missing-PPE Candidates={comp.missing_ppe_candidates or 'None'}, "
            f"Equipment={comp.equipment_detected or 'None'}."
        )
        for note in comp.advisory_notes:
            findings.append(f"[CV Advisory] {note}")
    else:
        findings.append("[CV Prediction Summary] No YOLO detections were supplied for cross-checking.")

    combined_vlm = f"{visual_summary} {vqa_answer}".lower()
    if cv_result and cv_result.compliance_summary.missing_ppe_candidates:
        findings.append(
            "[Cross-Modal Recommendation] YOLO flagged candidate missing-PPE region(s). "
            "Compare with VLM scene description to verify whether occlusion, distance, or camera angle affected detection."
        )
    if cv_result and ("hard hat" in combined_vlm or "helmet" in combined_vlm):
        helmet_cnt = cv_result.compliance_summary.ppe_items_detected.get("helmet", 0)
        if helmet_cnt == 0:
            findings.append(
                "[Cross-Modal Discrepancy Check] VLM narrative referenced head protection/hard hat while "
                "YOLO detected 0 'helmet' boxes. Human verification required to resolve potential VLM hallucination vs. CV miss."
            )
    if any(kw in combined_vlm for kw in ("ladder", "scaffold", "height", "roof", "edge")):
        findings.append(
            "[VLM Hazard Context] Potential elevated-work context mentioned by VLM; verify fall protection (harness/guardrails)."
        )
    if any(kw in combined_vlm for kw in ("forklift", "vehicle", "truck", "crane", "machinery")):
        findings.append(
            "[VLM Hazard Context] Heavy equipment or mobile vehicle context noted by VLM; verify high-visibility vests and spotter zones."
        )

    findings.append(
        "[Verification Gate] All CV and VLM findings above are model predictions, not verified regulatory violations."
    )
    return findings
