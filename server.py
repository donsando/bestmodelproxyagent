"""
FastAPI proxy server for intelligent prompt routing.
Listens on port 6389, routes requests to optimal models based on classification.
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from config_loader import load_config, FullConfig
from classifier import HybridClassifier, get_classifier
from providers import get_registry, create_provider
from stats import get_stats_db, RoutingRecord

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global state
config: FullConfig = None
classifier: HybridClassifier = None
registry = get_registry()
stats_db = get_stats_db()


def _init_providers(cfg: FullConfig) -> None:
    """(Re)initialize providers from config, injecting server-level timeout."""
    for provider_id, provider_config in cfg.providers.items():
        try:
            provider_dict = provider_config.model_dump()
            provider_dict["request_timeout"] = cfg.server.request_timeout
            provider = create_provider(
                provider_id, provider_config.type, provider_dict
            )
            registry.register(provider_id, provider)
            logger.info(f"Initialized provider: {provider_id}")
        except Exception as e:
            logger.error(f"Failed to initialize provider {provider_id}: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    # Startup
    global config, classifier

    logger.info("Starting router proxy...")

    try:
        config = load_config("config.yaml")
        logger.info(f"Loaded configuration from config.yaml")

        classifier = HybridClassifier(config)
        logger.info(f"Initialized classifier with {len(config.classification.categories)} categories")

        # Initialize providers
        _init_providers(config)

        logger.info(f"✅ Router ready on port {config.server.port}")

    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise

    yield

    # Shutdown: close all provider HTTP clients
    logger.info("Shutting down router...")
    for provider_id, provider in registry.get_all().items():
        client = getattr(provider, "client", None)
        if client is not None:
            try:
                await client.aclose()
                logger.debug(f"Closed HTTP client for provider: {provider_id}")
            except Exception as e:
                logger.warning(f"Error closing client for {provider_id}: {e}")


app = FastAPI(title="Intelligent Prompt Router", lifespan=lifespan)


# ============================================================================
# ROUTES
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    providers_health = {}
    for provider_id, provider in registry.get_all().items():
        try:
            is_healthy = await provider.health_check()
            providers_health[provider_id] = "healthy" if is_healthy else "unhealthy"
        except Exception as e:
            providers_health[provider_id] = f"error: {str(e)[:50]}"
    
    return {
        "status": "healthy",
        "providers": providers_health,
        "classifier_categories": len(config.classification.categories)
    }


@app.get("/v1/models")
async def list_models():
    """List all available models and their tiers."""
    all_models = {}
    
    for provider_id, provider in registry.get_all().items():
        for model_id in provider.get_available_models():
            all_models[model_id] = {
                "provider": provider_id,
                "display_name": provider.models.get(model_id, {}).get("display_name", model_id),
            }
    
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "owned_by": info["provider"],
                "display_name": info["display_name"],
            }
            for model_id, info in all_models.items()
        ]
    }


@app.post("/v1/classify")
async def classify_prompt(request: Request):
    """
    Debug endpoint: classify a prompt without routing it.
    
    Request body: {"prompt": "..."}
    """
    try:
        body = await request.json()
        prompt = body.get("prompt", "")
        
        if not prompt:
            raise ValueError("'prompt' field is required")
        
        result = classifier.classify(prompt)
        
        return {
            "prompt_length": len(prompt),
            "category": result.category,
            "tier": result.tier,
            "confidence": result.confidence,
            "scores": result.scores,
            "reasoning": result.reasoning,
        }
    
    except Exception as e:
        logger.error(f"Classification error: {e}")
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    Main routing endpoint - OpenAI-compatible chat/completions API.
    
    Supports both streaming and non-streaming requests.
    """
    start_time = time.time()
    
    try:
        # Parse request
        body = await request.json()
        messages = body.get("messages", [])
        stream = body.get("stream", False)
        model_override = body.get("model", "auto")

        if not messages:
            return JSONResponse(
                status_code=400,
                content={"error": "'messages' field is required"}
            )

        # Extract user prompt (last user message)
        user_prompt = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                # Content can be a list of parts (multimodal) or a plain string
                if isinstance(content, list):
                    user_prompt = " ".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                else:
                    user_prompt = content
                break

        if not user_prompt.strip():
            return JSONResponse(
                status_code=400,
                content={"error": "No user message with text content found in request"}
            )

        # Classify prompt
        classification = classifier.classify(user_prompt)
        tier = classification.tier
        category = classification.category
        confidence = classification.confidence

        logger.info(
            f"Routed: category={category}, tier={tier}, confidence={confidence:.2f}, "
            f"prompt_len={len(user_prompt)}"
        )

        # ------------------------------------------------------------------
        # PRIVACY GUARD: local_offline requests never go to the cloud
        # unless the user explicitly authorizes it in the prompt.
        # ------------------------------------------------------------------
        if category == "local_offline":
            has_local_provider = any(
                pid.startswith("local") or "ollama" in pid.lower()
                for pid in registry.list_providers()
            )
            if not has_local_provider:
                privacy_cfg = (config.privacy or {}).get("local_offline", {})
                fallback_default = privacy_cfg.get("cloud_fallback_default", False)
                keywords = privacy_cfg.get("override_keywords", [])
                prompt_lower = user_prompt.lower()
                user_authorized = fallback_default or any(
                    kw.lower() in prompt_lower for kw in keywords
                )

                if not user_authorized:
                    logger.warning(
                        "local_offline request blocked: no local provider available "
                        "and no explicit cloud fallback authorization in prompt"
                    )
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": (
                                "Local/offline request requires an available local "
                                "provider (e.g., Ollama). Cloud fallback is disabled "
                                "by default for privacy. To authorize a one-time cloud "
                                "fallback, include an override keyword in your prompt "
                                "(see privacy.local_offline.override_keywords in config.yaml)."
                            ),
                            "category": category,
                            "cloud_fallback": "disabled",
                        }
                    )
                else:
                    logger.info(
                        "local_offline request: user authorized cloud fallback explicitly"
                    )
                    # Route through the normal fallback chain (cloud)
                    tier = config.classification.default_tier

        # Select model
        provider_id, model_id = await select_model(tier, model_override)
        
        # Get provider
        provider = registry.get(provider_id)
        if not provider:
            raise ValueError(f"Provider not found: {provider_id}")

        # Prepare completion kwargs from request
        kwargs = {}
        for key in ["temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"]:
            if key in body:
                kwargs[key] = body[key]

        # Apply tier-level default params (min_max_tokens floor, thinking, etc.)
        tier_defaults = {}
        effective_tier = tier if tier in config.tiers else config.classification.default_tier
        if effective_tier in config.tiers:
            tier_defaults = config.tiers[effective_tier].default_params or {}

        min_max_tokens = tier_defaults.get("min_max_tokens")
        if min_max_tokens:
            current = kwargs.get("max_tokens") or 0
            if current < min_max_tokens:
                kwargs["max_tokens"] = min_max_tokens

        # Forward `thinking` preference (providers that support it will use it)
        if "thinking" in tier_defaults:
            kwargs["thinking"] = tier_defaults["thinking"]
        
        # Call provider
        latency_start = time.time()
        
        try:
            response = await provider.complete(
                messages=messages,
                model=model_id,
                stream=stream,
                **kwargs
            )
            
            latency_ms = (time.time() - latency_start) * 1000
            
            # Estimate cost
            estimated_cost = estimate_cost(
                provider_id, model_id, messages, response
            )
            
            # Log routing decision
            stats_db.log_routing(RoutingRecord(
                timestamp=datetime.now(),
                category=category,
                tier=tier,
                selected_model=model_id,
                provider=provider_id,
                prompt_length=len(user_prompt),
                confidence=confidence,
                latency_ms=latency_ms,
                estimated_cost=estimated_cost,
                success=True,
            ))
            
            # Handle streaming vs non-streaming
            if stream:
                # Convert to streaming response
                async def generate():
                    try:
                        async for chunk in response:
                            yield f"data: {json_serialize(chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                    except Exception as e:
                        logger.error(f"Stream error: {e}")
                        yield f"data: {json_serialize({'error': str(e)})}\n\n"
                
                return StreamingResponse(
                    generate(),
                    media_type="text/event-stream"
                )
            else:
                # Non-streaming response
                return convert_to_openai_format(response, model_id)
        
        except Exception as e:
            latency_ms = (time.time() - latency_start) * 1000
            logger.error(f"Provider error: {e}")

            stats_db.log_routing(RoutingRecord(
                timestamp=datetime.now(),
                category=category,
                tier=tier,
                selected_model=model_id,
                provider=provider_id,
                prompt_length=len(user_prompt),
                confidence=confidence,
                latency_ms=latency_ms,
                estimated_cost=0.0,
                success=False,
                error_message=str(e)[:200],
            ))

            # Provider failures are upstream errors → 502 Bad Gateway
            return JSONResponse(
                status_code=502,
                content={"error": f"Provider error ({provider_id}): {str(e)[:300]}"}
            )

    except Exception as e:
        logger.error(f"Routing error: {e}")
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )


@app.post("/reload")
async def reload_config():
    """
    Reload configuration without restarting the server.
    Re-creates the classifier and re-initializes providers (new ones added,
    existing ones replaced with fresh config and HTTP clients).
    """
    global config, classifier

    try:
        new_config = load_config("config.yaml")
        new_classifier = HybridClassifier(new_config)

        # Close old provider clients before replacing them
        for provider_id, provider in registry.get_all().items():
            client = getattr(provider, "client", None)
            if client is not None:
                try:
                    await client.aclose()
                except Exception as e:
                    logger.warning(f"Error closing client for {provider_id}: {e}")

        config = new_config
        classifier = new_classifier
        _init_providers(config)

        logger.info("Configuration reloaded successfully")
        return {
            "status": "reloaded",
            "categories": len(config.classification.categories),
            "providers": registry.list_providers(),
        }

    except Exception as e:
        logger.error(f"Config reload failed: {e}")
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )


@app.get("/stats")
async def get_stats():
    """Get usage statistics."""
    return stats_db.get_stats()


@app.get("/stats/recent")
async def get_recent_stats(limit: int = 50):
    """Get recent routing requests."""
    return {"recent_requests": stats_db.get_recent_requests(limit)}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

async def select_model(tier: int | str, model_override: str) -> tuple[str, str]:
    """
    Select best available model for a tier.
    
    Args:
        tier: Target tier
        model_override: Override model if not "auto"
    
    Returns:
        Tuple of (provider_id, model_id)
    
    Raises:
        ValueError: If no model available
    """
    
    # Handle model override
    if model_override != "auto":
        # Try to find provider for this model
        for provider_id, provider in registry.get_all().items():
            if model_override in provider.get_available_models():
                return provider_id, model_override
        
        logger.warning(f"Model not found: {model_override}, falling back to tier selection")
    
    # Get preferred models for tier
    if tier not in config.tiers:
        logger.warning(f"Unknown tier: {tier}, using default tier {config.classification.default_tier}")
        tier = config.classification.default_tier
    
    tier_config = config.tiers[tier]
    preferred = tier_config.preferred
    fallback = tier_config.fallback
    all_candidates = preferred + fallback
    
    # Try to find first available model
    for model_id in all_candidates:
        for provider_id, provider in registry.get_all().items():
            if model_id in provider.get_available_models():
                logger.debug(f"Selected {model_id} from {provider_id}")
                return provider_id, model_id
    
    raise ValueError(f"No available models for tier {tier}")


def estimate_cost(provider_id: str, model_id: str, messages: list, response) -> float:
    """
    Estimate API cost based on token usage.
    
    Args:
        provider_id: Provider identifier
        model_id: Model identifier
        messages: Request messages
        response: Provider response with usage info
    
    Returns:
        Estimated cost in USD
    """
    try:
        provider = registry.get(provider_id)
        if not provider:
            return 0.0
        
        input_cost, output_cost = provider.get_model_cost(model_id)
        
        # Get token counts from response
        if hasattr(response, 'usage'):
            prompt_tokens = response.usage.get("prompt_tokens", 0)
            completion_tokens = response.usage.get("completion_tokens", 0)
        else:
            prompt_tokens = 0
            completion_tokens = 0
        
        # Calculate cost (costs are per million tokens)
        total_cost = (prompt_tokens * input_cost + completion_tokens * output_cost) / 1_000_000
        
        return total_cost
    
    except Exception as e:
        logger.warning(f"Failed to estimate cost: {e}")
        return 0.0


def convert_to_openai_format(response, model_id: str) -> dict:
    """Convert provider response to OpenAI format."""
    if not response.choices:
        raise ValueError("No choices in response")
    
    choice = response.choices[0]
    
    return {
        "id": response.id or f"router-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": response.created or int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": choice.index,
                "message": choice.message,
                "finish_reason": choice.finish_reason,
            }
        ],
        "usage": response.usage,
    }


def json_serialize(obj) -> str:
    """Serialize object to JSON string."""
    import json
    try:
        return json.dumps(obj, default=str)
    except Exception as e:
        logger.error(f"JSON serialization error: {e}")
        return "{}"


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    # Load config to get port
    temp_config = load_config("config.yaml")
    
    uvicorn.run(
        "server:app",
        host=temp_config.server.host,
        port=temp_config.server.port,
        log_level=temp_config.server.log_level,
    )
