"""Tests for DeepSeek FastAPI client (text + image fallback) and intimacy analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from src.ai_client import (
    DeepSeekFastAPIClient,
    ImageAttachment,
    extract_json_object,
    strip_think_tags,
)
from src.analyzer import HistoryEntry, RelationshipAnalyzer
from src.config import Settings
from src.storage import AssistantStorage


def _make_settings(**overrides) -> Settings:
    defaults = dict(
        telegram_api_id=12345,
        telegram_api_hash="hash",
        telegram_session_name=Path("data/test_session"),
        ai_api_mode="openai",
        ai_endpoint_url="http://127.0.0.1:8000/api/personal/v1/chat/completions",
        ai_image_fallback_url="http://127.0.0.1:8000/api/personal/ask",
        ai_image_transport="openai_vision",
        ai_max_retries=0,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_strip_think_and_extract_json():
    raw = """<think>
Let's analyze Matin's tone carefully...
</think>
```json
{
  "intimacy_score": 5,
  "relationship_guess": "رفیق صمیمی",
  "addressing_style": "داش و مشتی",
  "vibe_notes": "شوخی زیاد و صمیمی",
  "tone_instruction": "با لحن دوستانه و صمیمی جواب بده بدون تقلید متین"
}
```
"""
    assert "<think>" not in strip_think_tags(raw)
    parsed = extract_json_object(raw)
    assert parsed is not None
    assert parsed["intimacy_score"] == 5
    assert parsed["relationship_guess"] == "رفیق صمیمی"


@pytest.mark.asyncio
async def test_openai_client_text_and_vision_payload():
    captured_requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), body))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "پاسخ تستی"}}]},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = DeepSeekFastAPIClient(_make_settings(), http_client=http_client)
        img = ImageAttachment(data=b"\xff\xd8\xff\xe0fakejpeg", mime_type="image/jpeg", filename="a.jpg")
        result = await client.chat(
            [{"role": "user", "content": "این عکس چیه؟"}],
            images=[img],
        )

    assert result == "پاسخ تستی"
    assert len(captured_requests) == 1
    url, body = captured_requests[0]
    assert url == "http://127.0.0.1:8000/api/personal/v1/chat/completions"
    content = body["messages"][0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_image_auto_fallback_to_universal_multipart():
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((str(request.url), request.headers.get("content-type", "")))
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(422, json={"detail": "content must be str"})
        return httpx.Response(200, json={"answer": "یک گربه نارنجی در عکس دیده می‌شود."})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = DeepSeekFastAPIClient(_make_settings(), http_client=http_client)
        img = ImageAttachment(data=b"PNGDATA", mime_type="image/png", filename="cat.png")
        result = await client.chat(
            [{"role": "user", "content": "توضیح بده"}],
            images=[img],
        )

    assert "گربه" in result
    assert len(calls) == 2
    assert calls[0][0].endswith("/api/personal/v1/chat/completions")
    assert calls[1][0].endswith("/api/personal/ask")
    assert "multipart/form-data" in calls[1][1]


@pytest.mark.asyncio
async def test_sse_stream_response_parsing():
    sse_body = (
        'data: {"choices":[{"delta":{"content":"<think>thinking</think>"}}]}\n'
        'data: {"choices":[{"delta":{"content":"سلام "}}]}\n'
        'data: {"choices":[{"delta":{"content":"دوست من"}}]}\n'
        "data: [DONE]\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse_body,
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = DeepSeekFastAPIClient(_make_settings(), http_client=http_client)
        result = await client.chat([{"role": "user", "content": "سلام"}])

    assert result == "سلام دوست من"


@pytest.mark.asyncio
async def test_intimacy_analyzer_uses_exact_prompt_and_caches():
    sent_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_prompts.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "intimacy_score": 4,
                                    "relationship_guess": "رفیق دانشگاهی",
                                    "addressing_style": "داداش",
                                    "vibe_notes": "شوخی و هماهنگی درس و پروژه",
                                    "tone_instruction": "صمیمی و محترمانه جواب بده",
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    storage = AssistantStorage(":memory:")
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        settings = _make_settings()
        client = DeepSeekFastAPIClient(settings, http_client=http_client)
        analyzer = RelationshipAnalyzer(settings, storage, client)

        history = [
            HistoryEntry(sender_is_owner=False, text="سلام متین کد {json} رو فرستادی؟"),
            HistoryEntry(sender_is_owner=True, text="سلام داداش الان می‌فرستم 😂"),
            HistoryEntry(sender_is_owner=False, text="دمت گرم"),
            HistoryEntry(sender_is_owner=True, text="چاکریم"),
            HistoryEntry(sender_is_owner=False, text="فردا کلاس میای؟"),
        ]
        profile1 = await analyzer.analyze_contact(
            user_id=101,
            display_name="سعید",
            username="saeed",
            history=history,
        )
        # Second call should come from SQLite cache (no second HTTP call)
        profile2 = await analyzer.analyze_contact(
            user_id=101,
            display_name="سعید",
            username="saeed",
            history=history,
        )

    assert len(sent_prompts) == 1
    assert "تو یک سیستم تحلیل مکالمه هستی" in sent_prompts[0]
    assert "کد {json}" in sent_prompts[0]
    assert profile1.intimacy_score == 4
    assert profile2.relationship_guess == "رفیق دانشگاهی"
    storage.close()
