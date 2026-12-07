"""Unified configuration loader combining settings.yaml and .env overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

# Prevent huggingface_hub xet transport stalls on macOS/restricted networks
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.utils.exceptions import ConfigurationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "settings.yaml"


class AppMetaConfig(BaseModel):
    name: str = "Multimodal Industrial Safety Inspection Copilot"
    version: str = "1.0.0"
    disclaimer: str = (
        "AI-assisted safety predictions are advisory recommendations requiring "
        "verification by a qualified safety inspector and do not constitute "
        "confirmed regulatory violations."
    )


class PathsConfig(BaseModel):
    datasets_dir: Path = Path("data/datasets")
    manuals_dir: Path = Path("data/manuals")
    sample_media_dir: Path = Path("data/sample_media")
    vector_store_dir: Path = Path("data/vector_store/safety_faiss")
    eda_dir: Path = Path("artifacts/eda")
    models_dir: Path = Path("artifacts/models")
    outputs_dir: Path = Path("artifacts/outputs")
    eval_results_dir: Path = Path("artifacts/eval_results")


class VisionConfig(BaseModel):
    base_model: str = "yolo11n.pt"
    finetuned_weights: Path = Path("artifacts/models/ppe_yolo11n_best.pt")
    image_size: int = 640
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    video_sample_fps: float = 1.0
    max_video_frames: int = 16
    target_classes: list[str] = Field(default_factory=list)
    ppe_positive_classes: list[str] = Field(default_factory=list)
    ppe_concern_classes: list[str] = Field(default_factory=list)


class VLMConfig(BaseModel):
    backend: str = "huggingface_local"
    model_id: str = "HuggingFaceTB/SmolVLM-Instruct"
    max_new_tokens: int = 384
    temperature: float = 0.1


class NLPConfig(BaseModel):
    chunk_size: int = 700
    chunk_overlap: int = 120
    min_chunk_chars: int = 80


class RAGConfig(BaseModel):
    embedding_model_id: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 4
    fetch_k: int = 12
    score_threshold: float = 0.35
    search_type: str = "similarity"
    mmr_lambda: float = 0.6


class LLMConfig(BaseModel):
    backend: str = "huggingface_local"
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    temperature: float = 0.1
    max_new_tokens: int = 512
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen2.5:3b"
    ollama_vlm_model: str = "llava:7b"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_llm_model: str = "gpt-4o-mini"
    openai_vlm_model: str = "gpt-4o-mini"


class AgentConfig(BaseModel):
    max_iterations: int = 8
    verbose: bool = True


class AppSettings(BaseModel):
    project_root: Path = PROJECT_ROOT
    app_env: str = "development"
    log_level: str = "INFO"
    device: str = "auto"
    app: AppMetaConfig = Field(default_factory=AppMetaConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    nlp: NLPConfig = Field(default_factory=NLPConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

    def resolve_path(self, relative_or_abs: Path | str) -> Path:
        """Resolve paths relative to project root if not already absolute."""
        path = Path(relative_or_abs)
        return path if path.is_absolute() else self.project_root / path

    def ensure_directories(self) -> None:
        """Create required workspace directories if they do not exist."""
        for attr in (
            "datasets_dir",
            "manuals_dir",
            "sample_media_dir",
            "eda_dir",
            "models_dir",
            "outputs_dir",
            "eval_results_dir",
        ):
            self.resolve_path(getattr(self.paths, attr)).mkdir(parents=True, exist_ok=True)
        self.resolve_path(self.paths.vector_store_dir).parent.mkdir(parents=True, exist_ok=True)


def resolve_device(preferred: str = "auto") -> str:
    """Select the best available PyTorch compute device."""
    import torch

    pref = preferred.lower().strip()
    if pref in {"cpu", "cuda", "mps"}:
        if pref == "cuda" and not torch.cuda.is_available():
            return "cpu"
        if pref == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            return "cpu"
        return pref

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Overlay environment variables onto parsed YAML configuration."""
    raw.setdefault("paths", {})
    raw.setdefault("vision", {})
    raw.setdefault("vlm", {})
    raw.setdefault("nlp", {})
    raw.setdefault("rag", {})
    raw.setdefault("llm", {})

    env_map: list[tuple[str, list[str], Any]] = [
        ("APP_ENV", ["app_env"], str),
        ("LOG_LEVEL", ["log_level"], str),
        ("DEVICE", ["device"], str),
        ("YOLO_WEIGHTS_PATH", ["vision", "finetuned_weights"], str),
        ("YOLO_BASE_MODEL", ["vision", "base_model"], str),
        ("YOLO_CONF_THRESHOLD", ["vision", "confidence_threshold"], float),
        ("YOLO_IOU_THRESHOLD", ["vision", "iou_threshold"], float),
        ("VLM_BACKEND", ["vlm", "backend"], str),
        ("VLM_MODEL_ID", ["vlm", "model_id"], str),
        ("VLM_MAX_NEW_TOKENS", ["vlm", "max_new_tokens"], int),
        ("LLM_BACKEND", ["llm", "backend"], str),
        ("LLM_MODEL_ID", ["llm", "model_id"], str),
        ("LLM_TEMPERATURE", ["llm", "temperature"], float),
        ("LLM_MAX_NEW_TOKENS", ["llm", "max_new_tokens"], int),
        ("OLLAMA_BASE_URL", ["llm", "ollama_base_url"], str),
        ("OLLAMA_LLM_MODEL", ["llm", "ollama_llm_model"], str),
        ("OLLAMA_VLM_MODEL", ["llm", "ollama_vlm_model"], str),
        ("OPENAI_API_KEY", ["llm", "openai_api_key"], str),
        ("OPENAI_BASE_URL", ["llm", "openai_base_url"], str),
        ("OPENAI_LLM_MODEL", ["llm", "openai_llm_model"], str),
        ("OPENAI_VLM_MODEL", ["llm", "openai_vlm_model"], str),
        ("EMBEDDING_MODEL_ID", ["rag", "embedding_model_id"], str),
        ("VECTOR_STORE_DIR", ["paths", "vector_store_dir"], str),
        ("RAG_TOP_K", ["rag", "top_k"], int),
        ("RAG_SCORE_THRESHOLD", ["rag", "score_threshold"], float),
        ("RAG_CHUNK_SIZE", ["nlp", "chunk_size"], int),
        ("RAG_CHUNK_OVERLAP", ["nlp", "chunk_overlap"], int),
    ]

    for env_key, nested_keys, caster in env_map:
        val = os.getenv(env_key)
        if val is None or val == "":
            continue
        try:
            typed_val = caster(val)
        except ValueError as exc:
            raise ConfigurationError(f"Invalid value for {env_key}={val!r}: {exc}") from exc

        cursor = raw
        for key in nested_keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[nested_keys[-1]] = typed_val

    return raw


@lru_cache(maxsize=2)
def load_settings(config_path: Path | None = None) -> AppSettings:
    """Load settings from YAML and .env file, validating with Pydantic."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    target = config_path or DEFAULT_CONFIG_PATH
    if not target.exists():
        raise ConfigurationError(f"Configuration file not found: {target}")

    try:
        with target.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Failed to parse YAML config {target}: {exc}") from exc

    merged = _apply_env_overrides(raw)
    settings = AppSettings.model_validate(merged)
    settings.ensure_directories()
    return settings
