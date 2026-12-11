"""Tests for SQLite storage and 7-minute idle ActivityTracker."""

from __future__ import annotations

import pytest

from src.activity import ActivityTracker
from src.storage import AssistantStorage, ContactProfile


class FakeClock:
    def __init__(self, initial: float = 1_000_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_7_minute_idle_activation_and_reset():
    clock = FakeClock()
    storage = AssistantStorage(":memory:")
    tracker = ActivityTracker(
        storage,
        idle_activation_seconds=420.0,
        start_active=False,
        clock=clock,
    )

    assert not tracker.is_bot_active()

    clock.advance(419.0)
    assert not tracker.is_bot_active()

    clock.advance(1.0)
    assert tracker.is_bot_active()

    # Matin reads a channel -> bot immediately goes standby for another 7 minutes
    epoch_before = tracker.activity_epoch
    tracker.record_human_activity("read_channel", chat_id=10012345)
    assert tracker.activity_epoch == epoch_before + 1
    assert not tracker.is_bot_active()

    clock.advance(419.9)
    assert not tracker.is_bot_active()

    clock.advance(0.2)
    assert tracker.is_bot_active()
    storage.close()


def test_bot_outgoing_messages_do_not_trigger_human_activity():
    clock = FakeClock()
    storage = AssistantStorage(":memory:")
    tracker = ActivityTracker(
        storage,
        idle_activation_seconds=420.0,
        start_active=True,
        clock=clock,
    )
    assert tracker.is_bot_active()

    # Simulate Telethon firing NewMessage(outgoing=True) WHILE send_message is in flight
    reply_text = "⚡ سلام! کمکت می‌کنم."
    with tracker.track_bot_send(chat_id=555, text=reply_text):
        assert tracker.is_bot_outgoing_message(chat_id=555, message_id=999, text=reply_text)

    # Register ID after send completes -> still recognized even without emoji text
    tracker.register_bot_sent_message(chat_id=555, message_id=999, kind="reply")
    assert tracker.is_bot_outgoing_message(chat_id=555, message_id=999, text="anything")

    # Manual message from Matin without emoji and unknown ID -> NOT a bot message
    assert not tracker.is_bot_outgoing_message(chat_id=555, message_id=1000, text="سلام چطوری؟")
    storage.close()


def test_intro_session_lifecycle():
    clock = FakeClock()
    storage = AssistantStorage(":memory:")

    # First time ever -> needs intro
    assert storage.needs_intro(42, intro_cooldown_hours=12.0, now=clock())

    # Bot sends first reply with intro -> follow-up should NOT repeat intro
    storage.mark_bot_reply(42, included_intro=True, now=clock())
    clock.advance(60.0)
    assert not storage.needs_intro(42, intro_cooldown_hours=12.0, now=clock())

    # After Matin manually interacts with user 42 -> next offline session NEEDS intro again
    clock.advance(60.0)
    storage.mark_human_interaction(42, now=clock())
    assert storage.needs_intro(42, intro_cooldown_hours=12.0, now=clock())

    # Mark intro sent again, then advance past 12h cooldown -> NEEDS intro again
    storage.mark_bot_reply(42, included_intro=True, now=clock())
    assert not storage.needs_intro(42, intro_cooldown_hours=12.0, now=clock())
    clock.advance(12 * 3600 + 5)
    assert storage.needs_intro(42, intro_cooldown_hours=12.0, now=clock())
    storage.close()


def test_profile_persistence_and_reset():
    clock = FakeClock()
    storage = AssistantStorage(":memory:")
    profile = ContactProfile(
        user_id=77,
        display_name="علی",
        username="ali_dev",
        intimacy_score=4,
        relationship_guess="رفیق صمیمی",
        addressing_style="داداش",
        vibe_notes="شوخی زیاد و خودمونی",
        tone_instruction="گرم و دوستانه جواب بده",
        analyzed_at=clock(),
        source_message_count=52,
    )
    storage.save_profile(profile)
    loaded = storage.get_profile(77)
    assert loaded is not None
    assert loaded.intimacy_score == 4
    assert loaded.relationship_guess == "رفیق صمیمی"
    assert storage.is_profile_fresh(loaded, ttl_hours=168.0, now=clock() + 3600)
    assert not storage.is_profile_fresh(loaded, ttl_hours=1.0, now=clock() + 3700)

    storage.reset_contact(77)
    assert storage.get_profile(77) is None
    storage.close()
