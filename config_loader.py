"""
Configuration loader with YAML parsing, environment variable interpolation, and validation.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field, ValidationError

# Load .env file if present (project-local secrets take precedence over
# system environment is NOT the default: existing env vars win).
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass  # python-dotenv is optional; env vars can be set via shell


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 6389
    log_level: str = "info"
    request_timeout: float = 120.0


class ModelConfig(BaseModel):
    display_name: str
    cost_per_mtok_input: float = 0.0
    cost_per_mtok_output: float = 0.0


class ProviderConfig(BaseModel):
    type: str  # "anthropic", "openai_compat"
    api_key: str
    base_url: Optional[str] = None
    models: Dict[str, ModelConfig]


class PatternConfig(BaseModel):
    pattern: str
    weight: float


class CategoryConfig(BaseModel):
    tier: int | str
    description: Optional[str] = None
    patterns: list[PatternConfig] = []
    negative_patterns: list[PatternConfig] = []


class LLMClassifierConfig(BaseModel):
    """Optional Layer-3 classifier (called only on low-confidence prompts)."""
    enabled: bool = False
    provider: str = "opencode_zen"
    model: str = "big-pickle"
    fallback_models: list[str] = Field(default_factory=list)
    max_tokens: int = 64
    temperature: float = 0.0
    timeout_seconds: float = 5.0
    max_prompt_chars: int = 2000
    fail_cooldown_seconds: float = 60.0
    max_consecutive_failures: int = 3


class ResponseMetaConfig(BaseModel):
    """How the router exposes which model handled a request."""
    append_footer: bool = False
    include_headers: bool = True
    # Use $model / $category / $tier / $confidence / $provider / $display_name
    # (dollar tokens avoid YAML brace collisions).
    footer_template: str = (
        "\n\n— routed: $model ($display_name) | $category | tier $tier | conf $confidence"
    )


class ClassificationConfig(BaseModel):
    confidence_threshold: float = 0.6
    default_tier: int = 2
    categories: Dict[str, CategoryConfig]
    heuristics: Optional[Dict[str, Any]] = None
    local_classifier: Optional[Dict[str, Any]] = None
    llm_classifier: Optional[LLMClassifierConfig] = None


class TierConfig(BaseModel):
    name: str
    preferred: list[str]
    fallback: list[str]
    default_params: Optional[Dict[str, Any]] = None


class FullConfig(BaseModel):
    server: ServerConfig
    providers: Dict[str, ProviderConfig]
    tiers: Dict[int | str, TierConfig]
    classification: ClassificationConfig
    privacy: Optional[Dict[str, Any]] = None
    response_meta: Optional[ResponseMetaConfig] = None


def interpolate_env_vars(value: Any, _missing: set[str] = None) -> Any:
    """Recursively interpolate ${VAR} in strings with environment variables.

    Missing variables are left as-is and collected in `_missing` so the
    caller can warn about them (e.g., unset API keys).
    """
    if _missing is None:
        _missing = set()
    if isinstance(value, str):
        # Replace ${VAR} with environment variable values
        def replace_var(match):
            var_name = match.group(1)
            env_value = os.getenv(var_name)
            if env_value is None:
                _missing.add(var_name)
                return match.group(0)
            return env_value

        return re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', replace_var, value)
    elif isinstance(value, dict):
        return {k: interpolate_env_vars(v, _missing) for k, v in value.items()}
    elif isinstance(value, list):
        return [interpolate_env_vars(item, _missing) for item in value]
    else:
        return value


def load_config(config_path: str = "config.yaml") -> FullConfig:
    """
    Load configuration from YAML file with environment variable interpolation.
    
    Args:
        config_path: Path to config.yaml file
    
    Returns:
        Validated FullConfig object
    
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML is invalid
        ValidationError: If configuration doesn't match schema
    """
    
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    # Load YAML
    with open(config_path, 'r') as f:
        raw_config = yaml.safe_load(f)
    
    if not raw_config:
        raise ValueError("Configuration file is empty")
    
    # Interpolate environment variables, collecting missing ones
    missing_vars: set[str] = set()
    config_dict = interpolate_env_vars(raw_config, missing_vars)

    if missing_vars:
        import logging
        logging.getLogger(__name__).warning(
            f"Environment variables not set: {sorted(missing_vars)}. "
            f"Affected values keep their ${{...}} placeholders and will fail at request time. "
            f"Set them via shell export or a .env file in the project directory."
        )

    # Validate and parse
    try:
        config = FullConfig(**config_dict)
    except ValidationError as e:
        raise ValueError(f"Configuration validation failed: {e}")

    return config


def get_provider_model_mapping(config: FullConfig) -> Dict[str, tuple[str, str]]:
    """
    Create a mapping of model_id -> (provider_id, full_model_id) for quick lookup.
    
    Args:
        config: FullConfig object
    
    Returns:
        Dictionary mapping model_id to (provider_id, model_id) tuple
    """
    mapping = {}
    for provider_id, provider in config.providers.items():
        for model_id in provider.models.keys():
            mapping[model_id] = (provider_id, model_id)
    return mapping


def get_category_tier(config: FullConfig, category: str) -> int:
    """Get the tier for a specific category."""
    return config.classification.categories[category].tier


def get_tier_models(config: FullConfig, tier: int | str) -> tuple[list[str], list[str]]:
    """
    Get preferred and fallback models for a tier.
    
    Returns:
        Tuple of (preferred_models, fallback_models)
    """
    tier_config = config.tiers[tier]
    return tier_config.preferred, tier_config.fallback


if __name__ == "__main__":
    # Quick test
    try:
        config = load_config("config.yaml")
        print(f"✅ Configuration loaded successfully")
        print(f"   Server: {config.server.host}:{config.server.port}")
        print(f"   Providers: {list(config.providers.keys())}")
        print(f"   Categories: {len(config.classification.categories)}")
        print(f"   Tiers: {list(config.tiers.keys())}")
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        exit(1)
