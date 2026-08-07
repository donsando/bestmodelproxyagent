"""
Anthropic (Claude) provider adapter.
Translates OpenAI format to Anthropic Messages API, including
function calling (tools/tool_use/tool_result) both streaming and non-streaming.
"""

import json
import logging
from typing import AsyncGenerator, Optional

import httpx

from .base import Provider, CompletionChoice, CompletionResponse

logger = logging.getLogger(__name__)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"


# ---------------------------------------------------------------------------
# Format conversion helpers
# ---------------------------------------------------------------------------

def _oai_to_anthropic_tools(tools) -> list:
    """Convert OpenAI `tools` list to Anthropic `tools` format."""
    result = []
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        func = tool.get("function", tool) if tool.get("type") == "function" else tool
        if not isinstance(func, dict):
            continue
        name = func.get("name") or ""
        if not name:
            continue
        result.append({
            "name": name,
            "description": func.get("description", ""),
            "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
        })
    return result


def _oai_to_anthropic_tool_choice(tool_choice):
    """Convert OpenAI `tool_choice` to Anthropic `tool_choice`."""
    if tool_choice in (None, "auto"):
        return "auto"
    if isinstance(tool_choice, str):
        return {"none": "none", "required": "any", "any": "any"}.get(tool_choice, "auto")
    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        func = tool_choice.get("function") or {}
        name = func.get("name") if isinstance(func, dict) else None
        if name:
            return {"type": "tool", "name": name}
        if choice_type in ("auto", "none", "any", "required"):
            return {"none": "none", "required": "any", "any": "any"}.get(choice_type, choice_type)
    return "auto"


def _content_blocks(content):
    """
    Convert OpenAI message content (str or list of parts) to Anthropic
    content blocks. Returns None when there is no usable content.
    """
    if isinstance(content, str):
        if not content.strip():
            return None
        return [{"type": "text", "text": content}]

    if isinstance(content, list):
        blocks = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in ("text", None):
                text = part.get("text", "")
                if text:
                    blocks.append({"type": "text", "text": text})
            elif ptype == "image_url":
                img = part.get("image_url")
                url = img.get("url", "") if isinstance(img, dict) else ""
                if url.startswith("data:"):
                    media_type, _, b64 = url.partition(",")
                    try:
                        media_type = media_type[len("data:"):].split(";")[0] or "image/png"
                    except Exception:
                        media_type = "image/png"
                    blocks.append({
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": b64},
                    })
                elif url.startswith("http"):
                    blocks.append({"type": "image", "source": {"type": "url", "url": url}})
        return blocks or None

    return None


def _convert_messages(messages: list) -> list:
    """
    Convert OpenAI messages to Anthropic messages, translating
    assistant `tool_calls` -> `tool_use` blocks and `tool` role messages
    -> `tool_result` blocks inside `user` messages.
    """
    converted: list[dict] = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "system":
            # System handled separately by the caller (Anthropic field).
            continue

        if role == "assistant":
            blocks = _content_blocks(content) or []
            for i, tc in enumerate(msg.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except (json.JSONDecodeError, TypeError):
                    arguments = {}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id") or f"toolu_{len(converted)}_{i}",
                    "name": fn.get("name", ""),
                    "input": arguments,
                })
            if not blocks:
                blocks = [{"type": "text", "text": ""}]
            converted.append({"role": "assistant", "content": blocks})

        elif role == "user":
            blocks = _content_blocks(content)
            if not blocks:
                continue
            # Merge user text into a pending tool_result user message
            # (Anthropic requires text after tool results in the same turn).
            if converted and converted[-1]["role"] == "user" and any(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in converted[-1]["content"]
            ):
                converted[-1]["content"].extend(blocks)
            else:
                converted.append({"role": "user", "content": blocks})

        elif role == "tool_result":
            result_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content if isinstance(content, str)
                           else json.dumps(content, default=str),
            }
            if converted and converted[-1]["role"] == "user" and all(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in converted[-1]["content"]
            ):
                converted[-1]["content"].append(result_block)
            else:
                converted.append({"role": "user", "content": [result_block]})

        else:
            blocks = _content_blocks(content)
            if blocks:
                converted.append({"role": "user", "content": blocks})

    return converted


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

        Converts OpenAI format to Anthropic Messages API format,
        including tool definitions and tool message history.
        """

        # Extract system message if present
        system_message = ""
        user_messages = messages

        if messages and messages[0].get("role") == "system":
            system_message = messages[0].get("content", "")
            if isinstance(system_message, list):
                system_message = " ".join(
                    part.get("text", "") for part in system_message
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            user_messages = messages[1:]

        request_body = {
            "model": model,
            "messages": _convert_messages(user_messages),
            "max_tokens": max_tokens or 4096,
            "temperature": temperature,
            "stream": stream,
        }

        if system_message:
            request_body["system"] = system_message

        # Tool definitions + choice (format conversion from OpenAI)
        if kwargs.get("tools"):
            anthropic_tools = _oai_to_anthropic_tools(kwargs["tools"])
            if anthropic_tools:
                request_body["tools"] = anthropic_tools
                if kwargs.get("tool_choice") is not None:
                    request_body["tool_choice"] = _oai_to_anthropic_tool_choice(kwargs["tool_choice"])

        # Add any extra kwargs (top_p, etc.)
        for key in ["top_p", "top_k", "stop_sequences"]:
            if key in kwargs:
                request_body[key] = kwargs[key]

        # OpenAI `stop` -> Anthropic `stop_sequences`
        if isinstance(kwargs.get("stop"), (list, str)):
            stop = kwargs["stop"]
            request_body.setdefault("stop_sequences", [stop] if isinstance(stop, str) else stop)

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

            # Extract text and tool_use blocks robustly.
            text_parts: list[str] = []
            tool_use_blocks: list[dict] = []
            for block in data.get("content", []):
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text" and "text" in block:
                    text_parts.append(block["text"])
                elif btype == "tool_use":
                    tool_use_blocks.append(block)

            if not text_parts and not tool_use_blocks:
                block_types = [
                    block.get("type") for block in data.get("content", [])
                    if isinstance(block, dict)
                ]
                logger.error(
                    f"Anthropic response has no text or tool_use block. "
                    f"Block types: {block_types}. Raw body: {json.dumps(data)[:500]}"
                )
                raise ValueError(
                    f"Anthropic returned no content (blocks: {block_types})"
                )

            message: dict = {"role": "assistant", "content": "".join(text_parts)}
            finish_reason = data.get("stop_reason", "end_turn")
            if tool_use_blocks:
                finish_reason = "tool_calls"
                message["tool_calls"] = [
                    {
                        "index": i,
                        "id": b.get("id") or f"toolu_{i}",
                        "type": "function",
                        "function": {
                            "name": b.get("name", ""),
                            "arguments": json.dumps(b.get("input", {}), ensure_ascii=False),
                        },
                    }
                    for i, b in enumerate(tool_use_blocks)
                ]

            choice = CompletionChoice(index=0, message=message, finish_reason=finish_reason)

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
        block_types: dict[int, str] = {}           # anthropic block index -> type
        tool_call_index: dict[int, int] = {}       # anthropic block index -> openai tool index
        tool_call_args: dict[int, str] = {}        # openai tool index -> partial arguments
        emitted_tool_calls = False

        try:
            async with self.client.stream("POST", "/messages", json=request_body) as response:
                response.raise_for_status()

                # SSE stream from Anthropic
                async for line in response.aiter_lines():
                    if not line or line.startswith(":"):
                        continue

                    if not line.startswith("data: "):
                        continue
                    try:
                        event_data = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue

                    etype = event_data.get("type")
                    block_index = event_data.get("index", 1)

                    if etype == "content_block_start":
                        block = event_data.get("block") or {}
                        btype = block.get("type")
                        block_types[block_index] = btype
                        if btype == "tool_use":
                            emitted_tool_calls = True
                            tc_index = len(tool_call_index)
                            tool_call_index[block_index] = tc_index
                            tool_call_args[tc_index] = ""
                            yield {
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": tc_index,
                                            "id": block.get("id") or f"toolu_{tc_index}",
                                            "type": "function",
                                            "function": {
                                                "name": block.get("name", ""),
                                                "arguments": "",
                                            },
                                        }]
                                    },
                                }]
                            }

                    elif etype == "content_block_delta":
                        delta = event_data.get("delta") or {}
                        btype = block_types.get(block_index)
                        delta_type = delta.get("type")

                        if delta_type == "text_delta" and btype == "text":
                            yield {
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": delta.get("text", "")},
                                }]
                            }

                        elif delta_type == "input_json_delta" and btype == "tool_use":
                            tc_index = tool_call_index.get(block_index)
                            if tc_index is not None:
                                tool_call_args[tc_index] += delta.get("partial_json", "")
                                yield {
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": tc_index,
                                                "function": {
                                                    "arguments": delta.get("partial_json", ""),
                                                },
                                            }]
                                        },
                                    }]
                                }

                    elif etype == "message_stop":
                        yield {
                            "choices": [{
                                "finish_reason": "tool_calls" if emitted_tool_calls else "stop",
                            }]
                        }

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