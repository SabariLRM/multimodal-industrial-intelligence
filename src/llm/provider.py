"""Unified LangChain chat model factory with native tool-calling support."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable, Sequence

import torch
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr

from src.config import AppSettings, load_settings, resolve_device
from src.utils.exceptions import ConfigurationError
from src.utils.logger import get_logger

logger = get_logger("safety_copilot.llm_provider")

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_HF_LLM_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _langchain_messages_to_hf_dicts(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain BaseMessage objects to Hugging Face chat-template dicts."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            converted.append({"role": "system", "content": str(msg.content)})
        elif isinstance(msg, HumanMessage):
            converted.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            entry: dict[str, Any] = {"role": "assistant", "content": str(msg.content or "")}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id", f"call_{idx}"),
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc.get("args", {}),
                        },
                    }
                    for idx, tc in enumerate(msg.tool_calls)
                ]
            converted.append(entry)
        elif isinstance(msg, ToolMessage):
            converted.append(
                {
                    "role": "tool",
                    "name": msg.name or "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": str(msg.content),
                }
            )
        else:
            converted.append({"role": "user", "content": str(msg.content)})
    return converted


def parse_qwen_tool_calls(raw_text: str) -> tuple[str, list[ToolCall]]:
    """Extract `<tool_call>{...}</tool_call>` payloads into LangChain ToolCall objects."""
    tool_calls: list[ToolCall] = []
    matches = _TOOL_CALL_RE.findall(raw_text)

    if not matches:
        # Fallback: check if model emitted bare JSON function call with name + arguments
        stripped = raw_text.strip()
        if stripped.startswith("{") and '"name"' in stripped and '"arguments"' in stripped:
            matches = [stripped]

    for idx, json_blob in enumerate(matches):
        try:
            payload = json.loads(json_blob)
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        args = payload.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw_arguments": args}
        if isinstance(name, str) and isinstance(args, dict):
            tool_calls.append(
                ToolCall(
                    name=name,
                    args=args,
                    id=f"call_{uuid.uuid4().hex[:10]}_{idx}",
                )
            )

    clean_text = _TOOL_CALL_RE.sub("", raw_text).strip()
    if tool_calls and clean_text.startswith("{") and '"name"' in clean_text:
        clean_text = ""
    return clean_text, tool_calls


class LocalQwenToolCallingChatModel(BaseChatModel):
    """LangChain BaseChatModel backed by local Transformers Qwen2.5-Instruct with tool calling."""

    model_id: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct")
    device: str = Field(default="cpu")
    temperature: float = Field(default=0.1)
    max_new_tokens: int = Field(default=512)

    _tokenizer: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "local-qwen-tool-calling"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "device": self.device,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        cache_key = (self.model_id, self.device)
        if cache_key in _HF_LLM_CACHE:
            self._tokenizer, self._model = _HF_LLM_CACHE[cache_key]
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading local LLM %s on device=%s ...", self.model_id, self.device)
        dtype = torch.float16 if self.device in {"mps", "cuda"} else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self._model.to(self.device)
        self._model.eval()
        _HF_LLM_CACHE[cache_key] = (self._tokenizer, self._model)

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        """Bind OpenAI-formatted tool schemas so LangChain agents can invoke tools."""
        formatted_tools = [convert_to_openai_tool(t) for t in tools]
        return super().bind(tools=formatted_tools, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._ensure_loaded()
        hf_messages = _langchain_messages_to_hf_dicts(messages)
        bound_tools = kwargs.get("tools")

        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if bound_tools:
            template_kwargs["tools"] = bound_tools

        prompt_text = self._tokenizer.apply_chat_template(hf_messages, **template_kwargs)
        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(kwargs.get("max_new_tokens", self.max_new_tokens)),
            "do_sample": self.temperature > 0.0,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        prompt_tokens = inputs["input_ids"].shape[1]
        generated_text = self._tokenizer.decode(
            output_ids[0][prompt_tokens:],
            skip_special_tokens=True,
        )

        if stop:
            for seq in stop:
                if seq in generated_text:
                    generated_text = generated_text.split(seq, 1)[0]

        clean_text, tool_calls = parse_qwen_tool_calls(generated_text)
        ai_msg = AIMessage(content=clean_text, tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


def build_chat_model(settings: AppSettings | None = None) -> BaseChatModel:
    """Instantiate the configured LangChain chat model (local HF, Ollama, or OpenAI-compatible)."""
    cfg = settings or load_settings()
    backend = cfg.llm.backend.lower().strip()

    if backend == "huggingface_local":
        return LocalQwenToolCallingChatModel(
            model_id=cfg.llm.model_id,
            device=resolve_device(cfg.device),
            temperature=cfg.llm.temperature,
            max_new_tokens=cfg.llm.max_new_tokens,
        )

    if backend == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.llm.ollama_llm_model,
            base_url=cfg.llm.ollama_base_url,
            temperature=cfg.llm.temperature,
        )

    if backend == "openai_compatible":
        from langchain_openai import ChatOpenAI

        if not cfg.llm.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY must be set in .env when LLM_BACKEND=openai_compatible."
            )
        return ChatOpenAI(
            model=cfg.llm.openai_llm_model,
            api_key=cfg.llm.openai_api_key,
            base_url=cfg.llm.openai_base_url,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_new_tokens,
        )

    raise ConfigurationError(
        f"Unsupported LLM_BACKEND={backend!r}. Expected 'huggingface_local', 'ollama', or 'openai_compatible'."
    )
