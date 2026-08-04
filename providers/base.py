"""
Abstract base class for LLM providers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncGenerator, Optional


@dataclass
class CompletionChoice:
    """Represents a single completion choice."""
    index: int
    message: dict
    finish_reason: str


@dataclass
class CompletionResponse:
    """Non-streaming completion response."""
    model: str
    choices: list[CompletionChoice]
    usage: dict
    id: Optional[str] = None
    created: Optional[int] = None


class Provider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, config: dict):
        """
        Initialize provider with configuration.
        
        Args:
            config: Provider configuration from config.yaml
        """
        self.config = config
        self.api_key = config.get("api_key", "")
        self.models = config.get("models", {})
    
    @abstractmethod
    async def complete(
        self,
        messages: list[dict],
        model: str,
        stream: bool = False,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> CompletionResponse | AsyncGenerator:
        """
        Send a completion request.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            model: Model identifier
            stream: Whether to stream the response
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific parameters
        
        Returns:
            CompletionResponse for non-streaming, AsyncGenerator for streaming
        """
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """
        Check if provider is healthy and accessible.
        
        Returns:
            True if provider is accessible, False otherwise
        """
        pass
    
    def get_available_models(self) -> list[str]:
        """
        Get list of available model IDs for this provider.
        
        Returns:
            List of model identifiers
        """
        return list(self.models.keys())
    
    def get_model_cost(self, model: str) -> tuple[float, float]:
        """
        Get cost per million tokens for input and output.
        
        Args:
            model: Model identifier
        
        Returns:
            Tuple of (input_cost_per_mtok, output_cost_per_mtok)
        """
        if model not in self.models:
            return 0.0, 0.0
        
        model_config = self.models[model]
        return (
            model_config.get("cost_per_mtok_input", 0.0),
            model_config.get("cost_per_mtok_output", 0.0)
        )
