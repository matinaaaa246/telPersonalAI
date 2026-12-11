"""Tests for responder formatting, intro rules, Saved Messages HTML, and bot safety guards."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from telethon.tl import types as tl_types

from src.activity import ActivityTracker
from src.ai_client import DeepSeekFastAPIClient, ImageAttachment
from src.bot import TelegramPersonalAI
from src.config import Settings
from src.responder import (
    AssistantResponder,
    IncomingTurn,
    format_final_reply_chunks,
    split_with_prefix,
)
from src.saved_logger import format_saved_message_html
from src.storage import AssistantStorage, ContactProfile


def _sample_profile(score: int = 3) -> ContactProfile:
    return ContactProfile(
        user_id=202,
        display_name="سارا <تست>",
        username="sara_t",
        intimacy_score=score,
        relationship_guess="همکار پروژه",
        addressing_style="خانم سارا",
        vibe_notes="هماهنگی کار و پروژه",
        tone_instruction="محترمانه و حرفه‌ای جواب بده",
        analyzed_at=1_000_000.0,
        source_message_count=20,
    )


def test_first_message_intro_and_lightning_prefix():
    chunks_first = format_final_reply_chunks(
        "⚡ سلام! حتماً، بفرمایید در چه موردی می‌تونم کمکتون کنم؟",
        owner_name="متین",
        emoji="⚡",
        include_intro=True,
    )
    assert len(chunks_first) == 1
    msg = chunks_first[0]
    assert msg.startswith("⚡ ")
    assert not msg.startswith("⚡ ⚡")
    assert "متین الان آفلاینه" in msg
    assert "نسخه بتا" in msg
    assert "ایموجی ⚡" in msg

    chunks_followup = format_final_reply_chunks(
        "⚡ فایل رو بررسی کردم و نکته اصلیش اینه.",
        owner_name="متین",
        emoji="⚡",
        include_intro=False,
    )
    assert len(chunks_followup) == 1
    assert chunks_followup[0].startswith("⚡ فایل رو بررسی کردم")
    assert "آفلاینه" not in chunks_followup[0]


def test_long_message_splitting_prefixes_every_chunk():
    long_text = "\n\n".join(["بخش آزمایشی " * 40 for _ in range(12)])
    chunks = split_with_prefix(long_text, prefix="⚡", max_length=600)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.startswith("⚡ ")
        assert len(chunk) <= 600


def test_saved_message_html_escaping():
    html_msg = format_saved_message_html(
        emoji="⚡",
        contact_id=202,
        contact_name="سارا <تست>",
        username="sara_t",
        profile=_sample_profile(),
        summary_topic="پرسید فایل <report> آماده شده یا نه",
        summary_reply="گفتم به متین منتقل می‌کنم",
        had_images=True,
        timestamp=datetime(2026, 12, 2, 17, 30),
    )
    assert html_msg.startswith("⚡ ")
    assert 'href="tg://user?id=202"' in html_msg
    assert "سارا &lt;تست&gt;" in html_msg
    assert "&lt;report&gt;" in html_msg
    assert "🖼 (شامل عکس)" in html_msg


@pytest.mark.asyncio
async def test_responder_parses_structured_json_and_handles_plain_fallback():
    responses = iter(
        [
            json.dumps(
                {
                    "reply": "عکس خطات رو دیدم؛ مشکل از پورت ۸۰۰۰ هست.",
                    "summary_topic": "اسکرین‌شات خطای سرور فرستاد",
                    "summary_reply": "گفتم مشکل از پورت ۸۰۰۰ هست و راه حل دادم",
                },
                ensure_ascii=False,
            ),
            "پاسخ متنی معمولی بدون جیسون",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": next(responses)}}]},
        )

    settings = Settings(
        telegram_api_id=1,
        telegram_api_hash="h",
        telegram_session_name=Path("data/test"),
        ai_max_retries=0,
    )
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = DeepSeekFastAPIClient(settings, http_client=http_client)
        responder = AssistantResponder(settings, client)

        turn_with_img = IncomingTurn(
            text_parts=["این ارور چیه؟"],
            images=[ImageAttachment(data=b"IMG", mime_type="image/jpeg", filename="err.jpg")],
        )
        res1 = await responder.generate_reply(
            profile=_sample_profile(),
            contact_name="سارا",
            recent_context=[],
            incoming_turn=turn_with_img,
            include_intro=True,
        )
        assert res1.included_intro is True
        assert res1.chunks[0].startswith("⚡ متین الان آفلاینه")
        assert "پورت ۸۰۰۰" in res1.chunks[0]
        assert res1.summary_topic == "اسکرین‌شات خطای سرور فرستاد"

        res2 = await responder.generate_reply(
            profile=_sample_profile(),
            contact_name="سارا",
            recent_context=[],
            incoming_turn=IncomingTurn(text_parts=["مرسی حل شد"]),
            include_intro=False,
        )
        assert res2.chunks[0] == "⚡ پاسخ متنی معمولی بدون جیسون"
        assert "مرسی حل شد" in res2.summary_topic


class FakeTelethonClient:
    """Minimal mock of TelegramClient for testing bot safety guards."""

    def __init__(self) -> None:
        self.sent_messages: list[tuple[object, str]] = []
        self._next_id = 500

    async def send_message(self, entity, message, **kwargs):
        self.sent_messages.append((entity, message))
        self._next_id += 1
        return SimpleNamespace(id=self._next_id)

    def action(self, entity, action):
        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        return _Ctx()

    async def get_messages(self, entity, limit=100):
        return []

    async def download_media(self, message, file=bytes):
        return b"\xff\xd8\xffFAKEJPG"

    def is_connected(self):
        return False


@pytest.mark.asyncio
async def test_bot_never_initiates_and_drops_online_messages_and_aborts_on_seen(tmp_path):
    settings = Settings(
        telegram_api_id=123,
        telegram_api_hash="abc",
        telegram_session_name=tmp_path / "sess",
        db_path=tmp_path / "test.db",
        start_active=False,
        message_debounce_seconds=0.05,
        idle_activation_minutes=7.0,
    )
    bot = TelegramPersonalAI(settings)
    bot.client = FakeTelethonClient()
    bot._me_id = 999999

    # 1. Hard invariant: cannot send PV reply with trigger_message_id <= 0
    with pytest.raises(RuntimeError):
        await bot._safe_send_pv_reply(
            user_id=1234,
            chunks=["⚡ سلام"],
            trigger_message_id=0,
            expected_epoch=0,
        )

    # 2. Message arriving while Matin is online (bot inactive) is immediately DROPPED
    sender = tl_types.User(id=1234, first_name="امیر", bot=False, is_self=False)

    async def _get_sender():
        return sender

    online_event = SimpleNamespace(
        is_private=True,
        out=False,
        id=10,
        chat_id=1234,
        raw_text="سلام متین",
        message=SimpleNamespace(action=None, photo=None, document=None),
        get_sender=_get_sender,
    )
    await bot._handle_incoming_message(online_event)
    assert bot._pending_batches == {}

    # 3. Activate bot, receive message, then Matin reads a chat before debounce completes -> ABORTED!
    bot.activity.force_activate_now()
    await bot._handle_incoming_message(online_event)
    assert 1234 in bot._pending_batches

    # Matin reads another user's PV -> cancels pending batch immediately
    await bot._handle_raw_read_update(
        tl_types.UpdateReadHistoryInbox(
            peer=tl_types.PeerUser(user_id=7777),
            max_id=50,
            still_unread_count=0,
            pts=1,
            pts_count=1,
        )
    )
    await asyncio.sleep(0.1)
    assert bot._pending_batches == {}
    assert bot.client.sent_messages == []

    # 4. Self-read of Saved Messages (me_id) MUST NOT disable the bot
    bot.activity.force_activate_now()
    assert bot.activity.is_bot_active()
    await bot._handle_raw_read_update(
        tl_types.UpdateReadHistoryInbox(
            peer=tl_types.PeerUser(user_id=999999),
            max_id=12,
            still_unread_count=0,
            pts=2,
            pts_count=1,
        )
    )
    assert bot.activity.is_bot_active()

    await bot.shutdown()


@pytest.mark.asyncio
async def test_end_to_end_pv_photo_reply_and_saved_messages_logging(tmp_path):
    """Full flow: incoming PV photo -> AI vision reply (with intro on msg 1, no intro on msg 2) -> Saved Messages log."""
    ai_calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ai_calls.append(body)
        # First call is intimacy analysis (single user message containing the base prompt)
        if len(ai_calls) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "intimacy_score": 4,
                                        "relationship_guess": "رفیق صمیمی",
                                        "addressing_style": "داش",
                                        "vibe_notes": "خودمونی و فنی",
                                        "tone_instruction": "صمیمی و کارراه‌انداز جواب بده",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )
        # Second call: photo reply
        if len(ai_calls) == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "reply": "عکس خطای پایتونت رو دیدم، کافیه دستور pip install httpx رو بزنی.",
                                        "summary_topic": "اسکرین‌شات خطای ModuleNotFoundError فرستاد",
                                        "summary_reply": "گفتم پکیج httpx رو نصب کنه",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )
        # Third call: follow-up text reply (intimacy is cached, so no extra analysis call!)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "reply": "خیلی هم عالی! کاری بود بگو، به متین هم خبر میدم.",
                                    "summary_topic": "تشکر کرد و گفت مشکلش حل شد",
                                    "summary_reply": "گفتم خوشحالم حل شده و به متین هم خبر میدم",
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    settings = Settings(
        telegram_api_id=123,
        telegram_api_hash="abc",
        telegram_session_name=tmp_path / "sess",
        db_path=tmp_path / "e2e.db",
        start_active=True,
        message_debounce_seconds=0.02,
        ai_max_retries=0,
    )
    bot = TelegramPersonalAI(settings)
    fake_tg = FakeTelethonClient()

    # Provide prior chat history so intimacy analyzer actually runs
    async def _get_messages(entity, limit=100):
        return [
            SimpleNamespace(id=5, out=True, raw_text="حله داش فردا میبینمت", action=None, photo=None, document=None),
            SimpleNamespace(id=4, out=False, raw_text="مرسی متین", action=None, photo=None, document=None),
            SimpleNamespace(id=3, out=True, raw_text="نوکرتم", action=None, photo=None, document=None),
            SimpleNamespace(id=2, out=False, raw_text="کد رو فرستادی؟", action=None, photo=None, document=None),
            SimpleNamespace(id=1, out=True, raw_text="اره الان", action=None, photo=None, document=None),
        ]

    fake_tg.get_messages = _get_messages
    bot.client = fake_tg
    bot._me_id = 999999

    from src.saved_logger import SavedMessagesLogger

    bot._saved_logger = SavedMessagesLogger(
        client=fake_tg,
        me_id=999999,
        activity=bot.activity,
        emoji="⚡",
    )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        bot.ai_client = DeepSeekFastAPIClient(settings, http_client=http_client)
        bot.analyzer.ai_client = bot.ai_client
        bot.responder.ai_client = bot.ai_client

        sender = tl_types.User(id=303, first_name="رضا", username="reza_k", bot=False, is_self=False)

        async def _get_sender():
            return sender

        # First incoming PV message WITH a photo
        photo_event = SimpleNamespace(
            is_private=True,
            out=False,
            id=20,
            chat_id=303,
            raw_text="این خطا چیه؟",
            message=SimpleNamespace(action=None, photo=object(), document=None),
            get_sender=_get_sender,
        )
        await bot._handle_incoming_message(photo_event)
        await asyncio.sleep(0.15)

        # Verify: 1 reply to user 303 (with intro + ⚡) AND 1 summary to Saved Messages ('me')
        assert len(fake_tg.sent_messages) == 2
        pv_target, pv_text = fake_tg.sent_messages[0]
        me_target, me_text = fake_tg.sent_messages[1]

        assert pv_target == 303
        assert pv_text.startswith("⚡ متین الان آفلاینه")
        assert "pip install httpx" in pv_text

        assert me_target == "me"
        assert me_text.startswith("⚡ ")
        assert "رضا" in me_text
        assert "ModuleNotFoundError" in me_text
        assert "🖼 (شامل عکس)" in me_text

        # Verify image was actually attached to the AI vision call!
        vision_last_msg = ai_calls[1]["messages"][-1]["content"]
        assert isinstance(vision_last_msg, list)
        assert any(block.get("type") == "image_url" for block in vision_last_msg)

        # Bot MUST still be active after sending PV reply + Saved Messages log!
        assert bot.activity.is_bot_active()

        # Second incoming PV message in same offline session -> NO intro repeated, NO extra intimacy call
        followup_event = SimpleNamespace(
            is_private=True,
            out=False,
            id=21,
            chat_id=303,
            raw_text="دمت گرم حل شد!",
            message=SimpleNamespace(action=None, photo=None, document=None),
            get_sender=_get_sender,
        )
        await bot._handle_incoming_message(followup_event)
        await asyncio.sleep(0.15)

        assert len(ai_calls) == 3  # intimacy was cached!
        assert len(fake_tg.sent_messages) == 4
        pv2_target, pv2_text = fake_tg.sent_messages[2]
        me2_target, me2_text = fake_tg.sent_messages[3]
        assert pv2_target == 303
        assert pv2_text.startswith("⚡ ")
        assert "متین الان آفلاینه" not in pv2_text
        assert me2_target == "me"
        assert "مشکلش حل شد" in me2_text

    await bot.shutdown()
