"""
FastAPI proxy server for intelligent prompt routing.
Listens on port 6389, routes requests to optimal models based on classification.
"""

import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime
from string import Template
from typing import Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

from config_loader import load_config, FullConfig, ResponseMetaConfig, LLMClassifierConfig
from classifier import HybridClassifier, ClassificationResult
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

# ------------------------------------------------------------------
# CIRCUIT BREAKER — tracks provider/model pairs that are temporarily
# unavailable (out of credits, rate-limited, down, timeout).
# ------------------------------------------------------------------
_PENALTY_BOX: dict[tuple[str, str], float] = {}

# Layer-3 LLM classifier cooldown after consecutive failures
_LLM_FAIL_COUNT = 0
_LLM_COOLDOWN_UNTIL = 0.0


def _is_available(pid: str, mid: str) -> bool:
    """Check whether a provider/model pair is not in a penalty box."""
    return time.time() >= _PENALTY_BOX.get((pid, mid), 0)


def _penalize(pid: str, mid: str, ttl_seconds: float) -> None:
    """Mark a provider/model as temporarily unavailable."""
    _PENALTY_BOX[(pid, mid)] = time.time() + ttl_seconds


def _classify_error(e: Exception) -> str:
    """
    Classify a provider error for retry decisions.

    Returns one of:
      "credit_exhausted" — no credits/quota (retry next, long TTL)
      "rate_limited"     — transient rate limit (retry next, short TTL)
      "provider_down"    — anything else, skip this candidate and try next
    """
    if isinstance(e, httpx.HTTPStatusError):
        status = e.response.status_code
        try:
            body = e.response.text.lower()
        except Exception:
            body = ""

        if status == 402:
            return "credit_exhausted"
        if status == 429:
            if any(w in body for w in [
                "insufficient_quota", "credit", "billing", "balance",
                "quota exceeded", "exceeded your current quota",
            ]):
                return "credit_exhausted"
            return "rate_limited"
        if status == 400 and ("arrearage" in body or "欠费" in body):
            return "credit_exhausted"
        if status in (401, 403):
            return "provider_down"  # skip this provider, try fallback
        if 500 <= status < 600:
            return "provider_down"
        return "provider_down"  # 400, 404, 405, etc. — skip, don't abort

    if isinstance(e, httpx.TimeoutException):
        return "timeout"
    if isinstance(e, httpx.ConnectError):
        return "provider_down"

    return "provider_down"


def _iter_candidates(tier: int | str):
    """Yield (provider_id, model_id, provider) in priority order for a tier."""
    tier_config = config.tiers[tier]
    seen_model_ids = set()
    for model_id in tier_config.preferred + tier_config.fallback:
        if model_id in seen_model_ids:
            continue
        seen_model_ids.add(model_id)
        for provider_id, provider in registry.get_all().items():
            if model_id in provider.get_available_models():
                yield provider_id, model_id, provider


def _response_meta() -> ResponseMetaConfig:
    return config.response_meta or ResponseMetaConfig()


def _llm_cfg() -> Optional[LLMClassifierConfig]:
    return config.classification.llm_classifier


def _display_name(provider_id: str, model_id: str) -> str:
    provider = registry.get(provider_id)
    if not provider:
        return model_id
    info = provider.models.get(model_id, {})
    if isinstance(info, dict):
        return info.get("display_name", model_id)
    return getattr(info, "display_name", model_id) or model_id


def _build_footer(model_id: str, provider_id: str, category: str, tier, confidence: float) -> str:
    meta = _response_meta()
    if not meta.append_footer:
        return ""
    tpl = Template(meta.footer_template)
    return tpl.safe_substitute(
        model=model_id,
        display_name=_display_name(provider_id, model_id),
        category=category,
        tier=str(tier),
        confidence=f"{confidence:.2f}",
        provider=provider_id,
    )


def _router_headers(model_id: str, provider_id: str, category: str, tier, confidence: float) -> dict:
    meta = _response_meta()
    if not meta.include_headers:
        return {}
    return {
        "X-Router-Model": model_id,
        "X-Router-Provider": provider_id,
        "X-Router-Category": str(category),
        "X-Router-Tier": str(tier),
        "X-Router-Confidence": f"{confidence:.4f}",
    }


def _parse_llm_category_json(text: str, valid_categories: set[str]) -> Optional[tuple[str, float]]:
    """Extract {category, confidence} from LLM text; tolerate markdown fences."""
    if not text:
        return None
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    cat = data.get("category")
    if cat not in valid_categories:
        return None
    try:
        conf = float(data.get("confidence", 0.7))
    except (TypeError, ValueError):
        conf = 0.7
    conf = max(0.0, min(1.0, conf))
    return cat, conf


async def _llm_reclassify(
    prompt: str,
    base: ClassificationResult,
) -> ClassificationResult:
    """
    Layer 3: optional free/fast model reclassify on low confidence.
    Never overrides local_offline. Falls back to `base` on any failure.
    """
    global _LLM_FAIL_COUNT, _LLM_COOLDOWN_UNTIL

    llm = _llm_cfg()
    if not llm or not llm.enabled:
        return base

    # Privacy veto: never let LLM move a local_offline decision
    if base.category == "local_offline":
        return base

    if time.time() < _LLM_COOLDOWN_UNTIL:
        logger.debug("LLM classifier in cooldown; skipping")
        return base

    threshold = config.classification.confidence_threshold
    # Only reclassify low-confidence or near-tie cases
    sorted_scores = sorted(base.scores.values(), reverse=True)
    near_tie = (
        len(sorted_scores) >= 2
        and (sorted_scores[0] - sorted_scores[1]) < 0.15
        and sorted_scores[0] > 0
    )
    if base.confidence >= threshold and not near_tie:
        return base

    provider_cfg = config.providers.get(llm.provider)
    if not provider_cfg:
        logger.warning(f"LLM classifier provider not configured: {llm.provider}")
        return base

    api_key = provider_cfg.api_key or ""
    if not api_key or api_key.startswith("${"):
        logger.warning("LLM classifier skipped: API key not set for provider")
        return base

    base_url = (provider_cfg.base_url or "").rstrip("/")
    if not base_url:
        logger.warning("LLM classifier skipped: no base_url")
        return base

    categories = config.classification.categories
    cat_lines = "\n".join(
        f"- {cid}: {cfg.description or cid}" for cid, cfg in categories.items()
    )
    system_prompt = (
        "You classify coding-agent prompts into EXACTLY ONE category.\n"
        f"Categories:\n{cat_lines}\n\n"
        'Reply with ONLY a JSON object: {"category":"<id>","confidence":0.0-1.0}\n'
        "No markdown, no explanation."
    )
    user_text = prompt[: llm.max_prompt_chars]

    models_to_try = [llm.model] + [m for m in llm.fallback_models if m != llm.model]
    last_err = None

    for model_id in models_to_try:
        try:
            async with httpx.AsyncClient(timeout=llm.timeout_seconds) as client:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_text},
                        ],
                        "temperature": llm.temperature,
                        "max_tokens": llm.max_tokens,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                content = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )

            parsed = _parse_llm_category_json(content, set(categories.keys()))
            if not parsed:
                last_err = f"unparseable response from {model_id}: {content[:120]!r}"
                continue

            cat, conf = parsed
            # Hard veto: LLM cannot invent local_offline without base evidence
            if cat == "local_offline" and base.category != "local_offline":
                logger.info("LLM suggested local_offline without base signal; ignored")
                return base

            tier = categories[cat].tier
            _LLM_FAIL_COUNT = 0
            logger.info(
                f"LLM reclassify: {base.category}->{cat} "
                f"(conf {base.confidence:.2f}->{conf:.2f}) via {model_id}"
            )
            return ClassificationResult(
                category=cat,
                tier=tier,
                confidence=conf,
                scores=base.scores,
                reasoning=f"LLM classify ({model_id}): {cat} ({conf:.2f}); was {base.reasoning}",
            )
        except Exception as e:
            last_err = str(e)
            logger.warning(f"LLM classifier model {model_id} failed: {e}")
            continue

    _LLM_FAIL_COUNT += 1
    if _LLM_FAIL_COUNT >= llm.max_consecutive_failures:
        _LLM_COOLDOWN_UNTIL = time.time() + llm.fail_cooldown_seconds
        _LLM_FAIL_COUNT = 0
        logger.warning(
            f"LLM classifier cooldown for {llm.fail_cooldown_seconds}s "
            f"after failures. Last error: {last_err}"
        )
    return base


class ProviderExhaustedError(Exception):
    """Raised when all providers/models for a tier have been exhausted."""
    pass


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
    """List all available models and the virtual `auto` router model."""
    data = [
        {
            "id": "auto",
            "object": "model",
            "owned_by": "router",
            "display_name": "Smart Router (Auto)",
        }
    ]

    seen = {"auto"}
    for provider_id, provider in registry.get_all().items():
        for model_id in provider.get_available_models():
            if model_id in seen:
                continue
            seen.add(model_id)
            models = provider.models or {}
            info = models.get(model_id, {})
            display = info.get("display_name", model_id) if isinstance(info, dict) else model_id
            data.append({
                "id": model_id,
                "object": "model",
                "owned_by": provider_id,
                "display_name": display,
            })

    return {"object": "list", "data": data}


@app.post("/v1/classify")
async def classify_prompt(request: Request):
    """
    Debug endpoint: classify a prompt without routing it.

    Request body: {"prompt": "..."} or {"messages": [...]}
    """
    try:
        body = await request.json()
        prompt = body.get("prompt", "")
        if not prompt and body.get("messages"):
            prompt = HybridClassifier.extract_prompt_from_messages(body["messages"])

        if not prompt:
            raise ValueError("'prompt' field is required")

        result = classifier.classify(prompt)
        result = await _llm_reclassify(prompt, result)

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
    try:
        body = await request.json()
        messages = body.get("messages", [])
        stream = body.get("stream", False)
        model_override = body.get("model", "auto")

        if not messages:
            return JSONResponse(
                status_code=400,
                content={"error": "'messages' field is required"}
            )

        # Classification text: last user + limited history signals
        user_prompt = HybridClassifier.extract_prompt_from_messages(messages)
        if not user_prompt.strip():
            return JSONResponse(
                status_code=400,
                content={"error": "No user message with text content found in request"}
            )

        # Layers 1+2 (sync), then optional Layer 3 LLM on low confidence
        classification = classifier.classify(user_prompt)
        classification = await _llm_reclassify(user_prompt, classification)
        tier = classification.tier
        category = classification.category
        confidence = classification.confidence

        logger.info(
            f"Routed: category={category}, tier={tier}, confidence={confidence:.2f}, "
            f"prompt_len={len(user_prompt)}"
        )

        # ------------------------------------------------------------------
        # PRIVACY GUARD: local_offline never goes to cloud unless authorized.
        # Runs AFTER classification (including Layer 3) so LLM cannot bypass.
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
                logger.info(
                    "local_offline request: user authorized cloud fallback explicitly"
                )
                tier = config.classification.default_tier

        tier_str = str(tier)
        effective_tier = tier if tier in config.tiers else config.classification.default_tier
        tier_defaults = (
            (config.tiers[effective_tier].default_params or {})
            if effective_tier in config.tiers else {}
        )

        kwargs = {}
        for key in ["temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "tools", "tool_choice"]:
            if key in body:
                kwargs[key] = body[key]
        if (mt := tier_defaults.get("min_max_tokens")) and (kwargs.get("max_tokens") or 0) < mt:
            kwargs["max_tokens"] = mt
        if "thinking" in tier_defaults:
            kwargs["thinking"] = tier_defaults["thinking"]

        if model_override not in (None, "", "auto"):
            selected_pid = selected_mid = selected_prov = None
            for pid, prov in registry.get_all().items():
                if model_override in prov.get_available_models():
                    selected_pid, selected_mid, selected_prov = pid, model_override, prov
                    break
            if selected_pid is None:
                return JSONResponse(
                    status_code=400,
                    content={"error": f"Model override not found: {model_override}"}
                )
            candidates = [(selected_pid, selected_mid, selected_prov)]
        else:
            candidates = list(_iter_candidates(effective_tier))

        last_error = None
        tried = []

        for pid, mid, prov in candidates:
            if not _is_available(pid, mid):
                logger.debug(f"Skipping penalised: {pid}/{mid}")
                continue

            tried.append(f"{pid}/{mid}")
            latency_start = time.time()

            try:
                response = await prov.complete(
                    messages=messages, model=mid, stream=stream, **kwargs
                )
                latency_ms = (time.time() - latency_start) * 1000
                estimated_cost = 0.0 if stream else estimate_cost(pid, mid, messages, response)

                headers = _router_headers(mid, pid, category, tier, confidence)
                footer = _build_footer(mid, pid, category, tier, confidence)

                if stream:
                    # Prime the stream BEFORE logging success: if the first
                    # chunk errors (e.g. 401), the retry loop catches it.
                    try:
                        first_chunk = await response.__anext__()
                    except StopAsyncIteration:
                        raise ProviderExhaustedError(f"Empty stream from {pid}/{mid}")

                    latency_ms = (time.time() - latency_start) * 1000
                    estimated_cost = 0.0  # unknown until stream ends

                    stats_db.log_routing(RoutingRecord(
                        timestamp=datetime.now(), category=category,
                        tier=tier, selected_model=mid, provider=pid,
                        prompt_length=len(user_prompt),
                        confidence=confidence, latency_ms=latency_ms,
                        estimated_cost=estimated_cost, success=True,
                    ))

                    async def generate(first=first_chunk, resp=response, footer_text=footer):
                        def wants_footer(payload):
                            if not footer_text or not isinstance(payload, dict):
                                return False
                            choices = payload.get("choices") or []
                            return bool(
                                choices
                                and choices[0].get("finish_reason")
                                and choices[0].get("finish_reason") != "tool_calls"
                            )

                        try:
                            if wants_footer(first):
                                yield (
                                    "data: "
                                    + json_serialize({
                                        "choices": [{
                                            "index": 0,
                                            "delta": {"content": footer_text},
                                        }]
                                    })
                                    + "\n\n"
                                )
                            yield f"data: {json_serialize(first)}\n\n"

                            async for chunk in resp:
                                if wants_footer(chunk):
                                    yield (
                                        "data: "
                                        + json_serialize({
                                            "choices": [{
                                                "index": 0,
                                                "delta": {"content": footer_text},
                                            }]
                                        })
                                        + "\n\n"
                                    )
                                yield f"data: {json_serialize(chunk)}\n\n"
                            yield "data: [DONE]\n\n"
                        except Exception as e:
                            logger.error(f"Stream error: {e}")
                            yield f"data: {json_serialize({'error': str(e)})}\n\n"

                    return StreamingResponse(
                        generate(),
                        media_type="text/event-stream",
                        headers=headers,
                    )

                # Non-streaming: response is complete, can log success now
                latency_ms = (time.time() - latency_start) * 1000
                estimated_cost = estimate_cost(pid, mid, messages, response)

                stats_db.log_routing(RoutingRecord(
                    timestamp=datetime.now(), category=category,
                    tier=tier, selected_model=mid, provider=pid,
                    prompt_length=len(user_prompt),
                    confidence=confidence, latency_ms=latency_ms,
                    estimated_cost=estimated_cost, success=True,
                ))

                payload = convert_to_openai_format(response, mid, footer=footer)
                return JSONResponse(content=payload, headers=headers)

            except Exception as e:
                latency_ms = (time.time() - latency_start) * 1000
                error_class = _classify_error(e)
                logger.warning(f"Provider {pid}/{mid} failed ({error_class}): {e}")

                stats_db.log_routing(RoutingRecord(
                    timestamp=datetime.now(), category=category,
                    tier=tier, selected_model=mid, provider=pid,
                    prompt_length=len(user_prompt),
                    confidence=confidence, latency_ms=latency_ms,
                    estimated_cost=0.0, success=False,
                    error_message=str(e)[:200],
                ))

                if error_class == "credit_exhausted":
                    _penalize(pid, mid, 300)
                    last_error = f"out of credits: {pid}/{mid}"
                    continue
                if error_class == "rate_limited":
                    _penalize(pid, mid, 30)
                    last_error = f"rate limited: {pid}/{mid}"
                    continue
                if error_class in ("provider_down", "timeout"):
                    ttl = 120 if error_class == "timeout" else 60
                    _penalize(pid, mid, ttl)
                    last_error = f"{error_class}: {pid}/{mid}"
                    continue
                return JSONResponse(
                    status_code=502,
                    content={"error": f"Provider error ({pid}): {str(e)[:300]}"}
                )

        return JSONResponse(
            status_code=502,
            content={
                "error": f"All providers exhausted for tier {tier_str}. "
                         f"Tried: {tried}. Last error: {last_error}"
            }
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
    global config, classifier, _LLM_FAIL_COUNT, _LLM_COOLDOWN_UNTIL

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
        _PENALTY_BOX.clear()
        _LLM_FAIL_COUNT = 0
        _LLM_COOLDOWN_UNTIL = 0.0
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


def convert_to_openai_format(response, model_id: str, footer: str = "") -> dict:
    """Convert provider response to OpenAI format, optionally appending footer."""
    if not response.choices:
        raise ValueError("No choices in response")

    choice = response.choices[0]
    message = dict(choice.message) if isinstance(choice.message, dict) else {"role": "assistant", "content": str(choice.message)}
    content = message.get("content") or ""
    if footer and isinstance(content, str) and not message.get("tool_calls"):
        message["content"] = content + footer

    return {
        "id": response.id or f"router-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": response.created or int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": choice.index,
                "message": message,
                "finish_reason": choice.finish_reason,
            }
        ],
        "usage": response.usage,
    }


def json_serialize(obj) -> str:
    """Serialize object to JSON string."""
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
