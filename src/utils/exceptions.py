"""Domain-specific exception hierarchy for the safety inspection copilot."""


class SafetyCopilotError(Exception):
    """Base exception for all errors in the Industrial Safety Copilot."""


class ConfigurationError(SafetyCopilotError):
    """Raised when configuration files or environment variables are invalid."""


class MediaProcessingError(SafetyCopilotError):
    """Raised when image or video decoding, sampling, or writing fails."""


class DetectionError(SafetyCopilotError):
    """Raised when YOLO model loading, training, or inference fails."""


class VLMError(SafetyCopilotError):
    """Raised when Vision-Language Model loading or generation fails."""


class DocumentIngestionError(SafetyCopilotError):
    """Raised when PDF/text parsing or chunking fails."""


class RAGPipelineError(SafetyCopilotError):
    """Raised when vector indexing, retrieval, or grounded generation fails."""


class AgentExecutionError(SafetyCopilotError):
    """Raised when tool-calling agent orchestration or tool execution fails."""
