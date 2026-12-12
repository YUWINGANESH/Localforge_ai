"""Model catalog and configuration schemas."""
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    """Details about an available local or cloud model."""
    name: str = Field(..., description="Model name/tag (e.g., 'deepseek-chat' or 'qwen2.5-coder:7b')")
    provider: str = Field("ollama", description="Provider identifier (deepseek, gemini, openai, anthropic, openrouter, ollama)")
    display_name: str | None = Field(None, description="Human-friendly display name")
    size_bytes: int | None = Field(None, description="Model file size in bytes (local models)")
    modified_at: datetime | None = Field(None, description="When the model was pulled or updated")
    format: str | None = Field(None, description="Model format (e.g., 'gguf' or 'cloud')")
    family: str | None = Field(None, description="Model architecture family")
    parameter_size: str | None = Field(None, description="Parameter scale or context size")
    quantization_level: str | None = Field(None, description="Quantization (e.g., 'Q4_K_M')")
    supports_tools: bool = Field(True, description="Whether the model supports native function calling")
    supports_thinking: bool = Field(False, description="Whether the model emits structured reasoning/thinking")
    configured: bool = Field(True, description="Whether the provider credentials are configured")
    is_active: bool = Field(False, description="Whether this is the currently selected active model")


class ModelListResponse(BaseModel):
    """Response containing available local and cloud models."""
    connected: bool = Field(..., description="Whether the active provider/daemon is reachable or configured")
    active_provider: str = Field("deepseek", description="Currently configured active provider")
    active_model: str = Field(..., description="Currently configured active model name")
    models: list[ModelInfo] = Field(default_factory=list, description="List of models discovered")
    providers: dict[str, Any] = Field(default_factory=dict, description="Provider readiness statuses")
    total_count: int = Field(0, description="Total count of discovered models")
    error: str | None = Field(None, description="Error message if provider/daemon is unreachable")


class SetActiveModelRequest(BaseModel):
    """Request to change active model and optionally provider."""
    model_name: str = Field(..., min_length=1, description="Name/tag of model to activate (or 'provider:model')")
    provider: str | None = Field(None, description="Optional provider override")


class ModelRecommendation(BaseModel):
    """Fitness assessment for one installed model on the current hardware."""
    name: str
    size_bytes: int | None = None
    placement: str = Field(..., description="'gpu', 'hybrid', 'cpu', or 'unknown'")
    expected_speed: str = Field(..., description="'fast', 'moderate', 'slow', or 'unknown'")
    reason: str
    recommended: bool = Field(False, description="Best overall choice for this machine")
    capabilities: list[str] = Field(default_factory=list, description="Capabilities reported by Ollama")
    supports_tools: bool = Field(False, description="Can drive the tool-calling assistant")


class ModelRecommendationsResponse(BaseModel):
    """Ranked model recommendations for the detected hardware."""
    connected: bool
    vram_gb: float | None = None
    ram_gb: float | None = None
    active_model: str
    recommendations: list[ModelRecommendation] = Field(default_factory=list)
    error: str | None = None
