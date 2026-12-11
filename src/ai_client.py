"""Async HTTP client for Matin's custom FastAPI DeepSeek server.

Supports all three endpoints exposed by the user's server:
- OpenAI-compatible: http://127.0.0.1:8000/api/personal/v1/chat/completions
- Universal:         http://127.0.0.1:8000/api/personal/ask
- DeepSeek:          http://127.0.0.1:8000/api/deepseek/personal

Includes:
- Image attachment analysis (OpenAI vision base64 + automatic multipart/JSON fallback)
- DeepSeek <think>...</think> tag stripping
- SSE streaming response parsing (if server streams even when stream=False)
- Balanced-brace JSON extraction for structured prompts
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from src.config import Settings

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(slots=True)
class ImageAttachment:
    data: bytes
    mime_type: str = "image/jpeg"
    filename: str = "photo.jpg"

    def to_data_uri(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime_type};base64,{encoded}"

    def to_base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")


class AIClientError(RuntimeError):
    """Raised when the AI API request fails after retries."""


def strip_think_tags(text: str) -> str:
    """Remove DeepSeek reasoning blocks (`<think>...</think>`) if present."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle edge case where model emitted stray closing tag
    if "</think>" in cleaned.lower():
        idx = cleaned.lower().rfind("</think>")
        cleaned = cleaned[idx + len("</think>") :]
    return cleaned.strip()


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly extract the first valid JSON object from an LLM response."""
    cleaned = strip_think_tags(raw_text)
    if not cleaned:
        return None

    candidates: list[str] = [cleaned]
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Balanced-brace scan across cleaned text
    start_positions = [i for i, ch in enumerate(cleaned) if ch == "{"]
    for start in start_positions:
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(cleaned)):
            ch = cleaned[end]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cleaned[start : end + 1]
                        try:
                            parsed = json.loads(snippet)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
    return None


def _parse_sse_text(raw_body: str) -> str:
    """Extract concatenated text deltas from Server-Sent Events (SSE) stream output."""
    chunks: list[str] = []
    for line in raw_body.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            chunks.append(payload)
            continue
        piece = _extract_text_from_json(obj)
        if piece:
            chunks.append(piece)
    return "".join(chunks).strip()


def _extract_text_from_json(data: Any) -> str:
    """Extract assistant text from OpenAI or custom FastAPI JSON schemas."""
    if isinstance(data, str):
        return data

    if not isinstance(data, dict):
        return ""

    # 1. Standard OpenAI Chat Completions & streaming delta formats
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
            delta = first.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                return delta["content"]
            if isinstance(first.get("text"), str):
                return first["text"]

    # 2. Common custom FastAPI response keys
    for key in ("response", "answer", "reply", "content", "text", "output", "result"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val
        if isinstance(val, dict):
            nested = _extract_text_from_json(val)
            if nested:
                return nested

    message = data.get("message")
    if isinstance(message, str) and message.strip():
        return message
    if isinstance(message, dict):
        nested = _extract_text_from_json(message)
        if nested:
            return nested

    nested_data = data.get("data")
    if isinstance(nested_data, (dict, str)):
        nested = _extract_text_from_json(nested_data)
        if nested:
            return nested

    return ""


def parse_api_response(response: httpx.Response) -> str:
    """Parse HTTP response from OpenAI/Universal/DeepSeek endpoint into plain text."""
    content_type = response.headers.get("content-type", "").lower()
    body_text = response.text

    if "text/event-stream" in content_type or body_text.lstrip().startswith("data:"):
        parsed_sse = _parse_sse_text(body_text)
        if parsed_sse:
            return strip_think_tags(parsed_sse)

    try:
        data = response.json()
    except ValueError:
        return strip_think_tags(body_text)

    extracted = _extract_text_from_json(data)
    if extracted:
        return strip_think_tags(extracted)

    raise AIClientError(
        f"Unrecognized AI response JSON shape from {response.url}: {body_text[:400]}"
    )


def _flatten_messages_to_prompt(messages: list[dict[str, Any]]) -> str:
    """Flatten chat messages into a single prompt string for Universal/DeepSeek endpoints."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_pieces = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            content_str = "\n".join(p for p in text_pieces if p)
        else:
            content_str = str(content)

        if not content_str.strip():
            continue
        if role == "system":
            parts.append(f"[SYSTEM INSTRUCTIONS]\n{content_str}")
        elif role == "assistant":
            parts.append(f"[ASSISTANT]\n{content_str}")
        else:
            parts.append(f"[USER]\n{content_str}")
    return "\n\n".join(parts)


class DeepSeekFastAPIClient:
    """Async client tailored for Matin's custom FastAPI DeepSeek wrapper."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.ai_timeout_seconds, connect=15.0)
        )

    async def close(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.settings.ai_api_key:
            headers["Authorization"] = f"Bearer {self.settings.ai_api_key}"
        return headers

    def _build_openai_payload(
        self,
        messages: list[dict[str, Any]],
        images: list[ImageAttachment] | None = None,
        temperature: float = 0.4,
    ) -> dict[str, Any]:
        prepared: list[dict[str, Any]] = []
        for msg in messages:
            prepared.append({"role": msg["role"], "content": msg["content"]})

        if images:
            # Attach images to the last user message using standard OpenAI vision content blocks
            target_idx = None
            for idx in range(len(prepared) - 1, -1, -1):
                if prepared[idx]["role"] == "user":
                    target_idx = idx
                    break
            if target_idx is None:
                prepared.append({"role": "user", "content": ""})
                target_idx = len(prepared) - 1

            existing_text = str(prepared[target_idx]["content"] or "")
            blocks: list[dict[str, Any]] = []
            if existing_text.strip():
                blocks.append({"type": "text", "text": existing_text})
            else:
                blocks.append(
                    {
                        "type": "text",
                        "text": "مخاطب این تصویر را ارسال کرده است. آن را دقیق تحلیل کن و پاسخ مناسب بده.",
                    }
                )
            for img in images:
                blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": img.to_data_uri()},
                    }
                )
            prepared[target_idx]["content"] = blocks

        return {
            "model": self.settings.ai_model,
            "messages": prepared,
            "temperature": temperature,
            "stream": False,
        }

    async def _post_with_retries(
        self,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
    ) -> httpx.Response:
        last_error: Exception | None = None
        attempts = max(1, self.settings.ai_max_retries + 1)

        for attempt in range(1, attempts + 1):
            try:
                response = await self._client.post(
                    url,
                    headers=self._headers(),
                    json=json_body,
                    data=data,
                    files=files,
                )
                if response.status_code in {429, 502, 503, 504} and attempt < attempts:
                    backoff = 1.5 * attempt
                    logger.warning(
                        "AI API returned %s on attempt %d/%d; retrying in %.1fs",
                        response.status_code,
                        attempt,
                        attempts,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    continue
                return response
            except (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
                last_error = exc
                if attempt < attempts:
                    backoff = 1.5 * attempt
                    logger.warning(
                        "AI API network error (%s) on attempt %d/%d; retrying in %.1fs",
                        exc,
                        attempt,
                        attempts,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                else:
                    raise AIClientError(f"AI API request to {url} failed: {exc}") from exc

        raise AIClientError(f"AI API request to {url} failed: {last_error}")

    async def _send_multipart(
        self,
        url: str,
        prompt: str,
        images: list[ImageAttachment],
    ) -> httpx.Response:
        field_name = self.settings.ai_multipart_file_field
        prompt_field = self.settings.ai_multipart_prompt_field
        files = [
            (field_name, (img.filename, img.data, img.mime_type))
            for img in images
        ]
        return await self._post_with_retries(
            url,
            data={prompt_field: prompt, "model": self.settings.ai_model},
            files=files,
        )

    async def _send_custom_json(
        self,
        url: str,
        messages: list[dict[str, Any]],
        images: list[ImageAttachment] | None = None,
    ) -> httpx.Response:
        prompt = _flatten_messages_to_prompt(messages)
        payload: dict[str, Any] = {
            "prompt": prompt,
            "message": prompt,
            "model": self.settings.ai_model,
            "stream": False,
        }
        if images:
            payload["images"] = [
                {
                    "filename": img.filename,
                    "mime_type": img.mime_type,
                    "base64": img.to_base64(),
                    "data_uri": img.to_data_uri(),
                }
                for img in images
            ]
            payload["image_base64"] = images[0].to_base64()
            payload["image_mime_type"] = images[0].mime_type
        return await self._post_with_retries(url, json_body=payload)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[ImageAttachment] | None = None,
        temperature: float = 0.4,
    ) -> str:
        """Send chat messages (and optional photos) to the configured FastAPI endpoint."""
        mode = self.settings.ai_api_mode
        url = self.settings.ai_endpoint_url
        has_images = bool(images)

        # Path 1: OpenAI-compatible mode (default: /api/personal/v1/chat/completions)
        if mode == "openai":
            if has_images and self.settings.ai_image_transport == "multipart":
                target_url = self.settings.ai_image_fallback_url or url
                resp = await self._send_multipart(
                    target_url, _flatten_messages_to_prompt(messages), images or []
                )
            elif has_images and self.settings.ai_image_transport == "json_base64":
                target_url = self.settings.ai_image_fallback_url or url
                resp = await self._send_custom_json(target_url, messages, images)
            else:
                payload = self._build_openai_payload(messages, images=images, temperature=temperature)
                resp = await self._post_with_retries(url, json_body=payload)

                # Automatic fallback if OpenAI endpoint rejects multimodal array content
                if (
                    has_images
                    and resp.status_code in {400, 415, 422, 500}
                    and self.settings.ai_image_fallback_url
                ):
                    logger.warning(
                        "Primary endpoint %s returned %s for image payload (%s). "
                        "Trying image fallback %s (multipart then json_base64).",
                        url,
                        resp.status_code,
                        resp.text[:200],
                        self.settings.ai_image_fallback_url,
                    )
                    fallback_url = self.settings.ai_image_fallback_url
                    prompt = _flatten_messages_to_prompt(messages)
                    resp = await self._send_multipart(fallback_url, prompt, images or [])
                    if resp.status_code in {400, 415, 422}:
                        resp = await self._send_custom_json(fallback_url, messages, images)

        # Path 2: Universal (/api/personal/ask) or DeepSeek (/api/deepseek/personal)
        else:
            if has_images and self.settings.ai_image_transport == "multipart":
                resp = await self._send_multipart(
                    url, _flatten_messages_to_prompt(messages), images or []
                )
                if resp.status_code in {400, 415, 422}:
                    resp = await self._send_custom_json(url, messages, images)
            elif has_images and self.settings.ai_image_transport == "openai_vision":
                payload = self._build_openai_payload(messages, images=images, temperature=temperature)
                resp = await self._post_with_retries(url, json_body=payload)
                if resp.status_code in {400, 415, 422}:
                    resp = await self._send_multipart(
                        url, _flatten_messages_to_prompt(messages), images or []
                    )
            else:
                resp = await self._send_custom_json(url, messages, images)

        if resp.status_code >= 400:
            raise AIClientError(
                f"AI endpoint {resp.url} returned HTTP {resp.status_code}: {resp.text[:500]}"
            )

        return parse_api_response(resp)

    async def inspect_openapi(self) -> dict[str, Any] | None:
        """Fetch `/openapi.json` from the FastAPI base server for diagnostics."""
        parsed_url = httpx.URL(self.settings.ai_endpoint_url)
        openapi_url = f"{parsed_url.scheme}://{parsed_url.netloc.decode('ascii')}/openapi.json"
        try:
            resp = await self._client.get(openapi_url, headers=self._headers(), timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return data
        except Exception:
            return None
        return None
