"""
Provider registry and factory.
"""

import logging
from typing import Optional

from .base import Provider
from .anthropic_provider import AnthropicProvider
from .openai_compat_provider import OpenAICompatProvider

logger = logging.getLogger(__name__)

# Provider class mapping
PROVIDER_TYPES = {
    "anthropic": AnthropicProvider,
    "openai_compat": OpenAICompatProvider,
}


class ProviderRegistry:
    """Registry for managing multiple LLM providers."""
    
    def __init__(self):
        self._providers: dict[str, Provider] = {}
    
    def register(self, provider_id: str, provider: Provider) -> None:
        """
        Register a provider instance.
        
        Args:
            provider_id: Unique identifier for the provider
            provider: Provider instance
        """
        self._providers[provider_id] = provider
        logger.info(f"Registered provider: {provider_id}")
    
    def get(self, provider_id: str) -> Optional[Provider]:
        """
        Get a provider by ID.
        
        Args:
            provider_id: Provider identifier
        
        Returns:
            Provider instance or None if not found
        """
        return self._providers.get(provider_id)
    
    def get_all(self) -> dict[str, Provider]:
        """Get all registered providers."""
        return self._providers.copy()
    
    def list_providers(self) -> list[str]:
        """Get list of provider IDs."""
        return list(self._providers.keys())
    
    def list_all_models(self) -> dict[str, list[str]]:
        """
        Get all available models across all providers.
        
        Returns:
            Dict mapping provider_id to list of model IDs
        """
        return {
            provider_id: provider.get_available_models()
            for provider_id, provider in self._providers.items()
        }


def create_provider(provider_id: str, provider_type: str, config: dict) -> Provider:
    """
    Factory function to create a provider instance.
    
    Args:
        provider_id: Identifier for this provider
        provider_type: Type of provider (anthropic, openai_compat, etc.)
        config: Configuration dict for the provider
    
    Returns:
        Provider instance
    
    Raises:
        ValueError: If provider type is not recognized
    """
    if provider_type not in PROVIDER_TYPES:
        raise ValueError(
            f"Unknown provider type: {provider_type}. "
            f"Available types: {list(PROVIDER_TYPES.keys())}"
        )
    
    provider_class = PROVIDER_TYPES[provider_type]
    return provider_class(config)


# Global registry instance
_global_registry: Optional[ProviderRegistry] = None


def get_registry() -> ProviderRegistry:
    """Get or create the global provider registry."""
    global _global_registry
    if _global_registry is None:
        _global_registry = ProviderRegistry()
    return _global_registry
