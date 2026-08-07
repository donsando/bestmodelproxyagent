"""
Generic OpenAI-compatible provider adapter.
Works with any provider that implements the OpenAI chat/completions API.
Used for: DeepSeek, Ollama, and future providers (Kimi, MiniMax, GLM, Grok, etc.)
"""

import json
import logging
from typing import AsyncGenerator, Optional

import httpx

from .base import Provider, CompletionChoice, CompletionResponse

logger = logging.getLogger(__name__)


class OpenAICompatProvider(Provider):
    """Provider for OpenAI-compatible endpoints."""
    
    def __init__(self, config: dict):
        super().__init__(config)
        self.base_url = config.get("base_url", "https://api.openai.com/v1")
        
        # Build headers
        headers = {
            "content-type": "application/json",
        }
        
        if self.api_key and self.api_key != "ollama":
            headers["authorization"] = f"Bearer {self.api_key}"
        
        # Allow custom headers from config
        if "headers" in config:
            headers.update(config["headers"])

        timeout = config.get("request_timeout", 120.0)
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout
        )
    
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
        Send a completion request to OpenAI-compatible endpoint.
        """
        
        # Build request
        request_body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        
        if max_tokens:
            request_body["max_tokens"] = max_tokens

        # Add any extra kwargs
        for key in ["top_p", "top_k", "frequency_penalty", "presence_penalty", "stop", "tools", "tool_choice"]:
            if key in kwargs:
                request_body[key] = kwargs[key]

        # Extended thinking control (DeepSeek hybrid models accept "thinking").
        # Only forwarded when explicitly provided — never guessed.
        if "thinking" in kwargs:
            thinking_val = kwargs["thinking"]
            if isinstance(thinking_val, bool):
                request_body["thinking"] = {"type": "enabled" if thinking_val else "disabled"}
            else:
                request_body["thinking"] = thinking_val
        
        if stream:
            return self._stream_complete(request_body)
        else:
            return await self._non_stream_complete(request_body)
    
    async def _non_stream_complete(self, request_body: dict) -> CompletionResponse:
        """Handle non-streaming completion."""
        try:
            response = await self.client.post("/chat/completions", json=request_body)
            response.raise_for_status()
            
            data = response.json()
            
            # Convert to standard format (preserve tool_calls if present)
            raw_message = data["choices"][0].get("message", {})
            choice = CompletionChoice(
                index=0,
                message=raw_message,
                finish_reason=data["choices"][0].get("finish_reason", "stop")
            )
            
            return CompletionResponse(
                model=request_body["model"],
                choices=[choice],
                usage=data.get("usage", {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                }),
                id=data.get("id", ""),
                created=data.get("created")
            )
        
        except httpx.HTTPError as e:
            logger.error(f"OpenAI-compatible API error: {e}")
            raise
    
    async def _stream_complete(self, request_body: dict) -> AsyncGenerator:
        """Handle streaming completion with Server-Sent Events."""
        last_finish_reason = None
        try:
            async with self.client.stream("POST", "/chat/completions", json=request_body) as response:
                response.raise_for_status()

                # SSE stream
                async for line in response.aiter_lines():
                    if not line or line.startswith(":"):
                        continue

                    if line.startswith("data: "):
                        data_str = line[6:]

                        if data_str == "[DONE]":
                            yield {"choices": [{"finish_reason": last_finish_reason or "stop"}]}
                            break

                        try:
                            event_data = json.loads(data_str)

                            # Forward the delta if present
                            if event_data.get("choices"):
                                choice = event_data["choices"][0]
                                if choice.get("finish_reason"):
                                    last_finish_reason = choice["finish_reason"]
                                if choice.get("delta"):
                                    yield {
                                        "choices": [{
                                            "delta": choice["delta"],
                                            "index": choice.get("index", 0)
                                        }]
                                    }

                        except json.JSONDecodeError:
                            continue
        
        except httpx.HTTPError as e:
            logger.error(f"OpenAI-compatible stream error: {e}")
            raise
    
    async def health_check(self) -> bool:
        """Check if endpoint is accessible."""
        try:
            response = await self.client.get("/models", timeout=5.0)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"OpenAI-compatible health check failed: {e}")
            return False
