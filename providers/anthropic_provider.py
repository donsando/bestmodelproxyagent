"""
Anthropic (Claude) provider adapter.
Translates OpenAI format to Anthropic Messages API.
"""

import json
import logging
from typing import AsyncGenerator, Optional

import httpx

from .base import Provider, CompletionChoice, CompletionResponse

logger = logging.getLogger(__name__)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(Provider):
    """Provider for Anthropic Claude models."""
    
    def __init__(self, config: dict):
        super().__init__(config)
        # Allow overriding the base URL (e.g., OpenCode Zen's /messages endpoint)
        self.base_url = config.get("base_url") or ANTHROPIC_API_URL
        timeout = config.get("request_timeout", 120.0)
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._get_headers(),
            timeout=timeout
        )
    
    def _get_headers(self) -> dict:
        """Build HTTP headers for Anthropic API."""
        return {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
    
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
        Send a completion request to Claude.
        
        Converts OpenAI format to Anthropic Messages API format.
        """
        
        # Extract system message if present
        system_message = ""
        user_messages = messages
        
        if messages and messages[0].get("role") == "system":
            system_message = messages[0].get("content", "")
            user_messages = messages[1:]
        
        # Build Anthropic request
        request_body = {
            "model": model,
            "messages": user_messages,
            "max_tokens": max_tokens or 4096,
            "temperature": temperature,
            "stream": stream,
        }
        
        if system_message:
            request_body["system"] = system_message
        
        # Add any extra kwargs (top_p, etc.)
        for key in ["top_p", "top_k", "stop_sequences"]:
            if key in kwargs:
                request_body[key] = kwargs[key]
        
        if stream:
            return self._stream_complete(request_body)
        else:
            return await self._non_stream_complete(request_body)
    
    async def _non_stream_complete(self, request_body: dict) -> CompletionResponse:
        """Handle non-streaming completion."""
        try:
            response = await self.client.post("/messages", json=request_body)
            response.raise_for_status()
            
            data = response.json()
            
            # Extract text from content blocks robustly.
            # Anthropic may return thinking/tool_use blocks before text blocks.
            text_parts = [
                block["text"]
                for block in data.get("content", [])
                if isinstance(block, dict) and block.get("type") == "text" and "text" in block
            ]
            
            if not text_parts:
                block_types = [
                    block.get("type") for block in data.get("content", [])
                    if isinstance(block, dict)
                ]
                logger.error(
                    f"Anthropic response has no text block. "
                    f"Block types: {block_types}. Raw body: {json.dumps(data)[:500]}"
                )
                raise ValueError(
                    f"Anthropic returned no text content (blocks: {block_types})"
                )
            
            # Convert Anthropic response to OpenAI format
            choice = CompletionChoice(
                index=0,
                message={
                    "role": "assistant",
                    "content": "".join(text_parts)
                },
                finish_reason=data.get("stop_reason", "end_turn")
            )
            
            return CompletionResponse(
                model=request_body["model"],
                choices=[choice],
                usage={
                    "prompt_tokens": data.get("usage", {}).get("input_tokens", 0),
                    "completion_tokens": data.get("usage", {}).get("output_tokens", 0),
                    "total_tokens": data.get("usage", {}).get("input_tokens", 0) + data.get("usage", {}).get("output_tokens", 0)
                },
                id=data.get("id", ""),
                created=None
            )
        
        except httpx.HTTPError as e:
            logger.error(f"Anthropic API error: {e}")
            raise
    
    async def _stream_complete(self, request_body: dict) -> AsyncGenerator:
        """Handle streaming completion with Server-Sent Events."""
        try:
            async with self.client.stream("POST", "/messages", json=request_body) as response:
                response.raise_for_status()
                
                # SSE stream from Anthropic
                async for line in response.aiter_lines():
                    if not line or line.startswith(":"):
                        continue
                    
                    if line.startswith("data: "):
                        try:
                            event_data = json.loads(line[6:])
                            
                            # Convert Anthropic stream events to OpenAI format
                            if event_data.get("type") == "content_block_delta":
                                delta = event_data.get("delta", {})
                                if delta.get("type") == "text_delta":
                                    yield {
                                        "choices": [{
                                            "delta": {"content": delta.get("text", "")},
                                            "index": 0
                                        }]
                                    }
                            
                            elif event_data.get("type") == "message_stop":
                                yield {"choices": [{"finish_reason": "stop"}]}
                        
                        except json.JSONDecodeError:
                            continue
        
        except httpx.HTTPError as e:
            logger.error(f"Anthropic stream error: {e}")
            raise
    
    async def health_check(self) -> bool:
        """Check if Anthropic API is accessible."""
        try:
            # Use a minimal request to /models endpoint
            response = await self.client.get("/models", timeout=5.0)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Anthropic health check failed: {e}")
            return False
