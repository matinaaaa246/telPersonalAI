"""Presence & idle-activation tracker for Matin's Telegram account.

Core rule:
- Matin is considered ONLINE/ACTIVE whenever he reads ("seens") ANY chat, group,
  or channel, OR sends/edits a manual outgoing message anywhere.
- Messages sent by the bot itself (replies, Saved Messages reports, command replies)
  NEVER count as Matin's manual activity.
- The bot activates ONLY after `idle_activation_seconds` (default: 7 minutes)
  have elapsed with zero human read/message activity.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator

from src.storage import AssistantStorage

logger = logging.getLogger(__name__)


def _normalize_signature(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.strip().split())[:160]


@dataclass(slots=True)
class ActivityStatus:
    mode: str  # auto | force_on | force_off
    is_bot_active: bool
    idle_seconds: float
    remaining_seconds: float
    last_activity_at: float
    last_activity_reason: str


class ActivityTracker:
    """Tracks Matin's human activity and guards against bot self-triggers."""

    VALID_MODES = {"auto", "force_on", "force_off"}

    def __init__(
        self,
        storage: AssistantStorage,
        *,
        idle_activation_seconds: float = 420.0,
        bot_emoji_prefix: str = "⚡",
        start_active: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.storage = storage
        self.idle_activation_seconds = idle_activation_seconds
        self.bot_emoji_prefix = bot_emoji_prefix
        self._clock = clock or time.time

        now = self._clock()
        if start_active:
            self._last_human_activity_at = now - idle_activation_seconds - 1.0
            self._last_activity_reason = "startup_active"
        else:
            self._last_human_activity_at = now
            self._last_activity_reason = "startup_standby"

        saved_mode = storage.get_state("activity_mode", "auto") or "auto"
        self._mode = saved_mode if saved_mode in self.VALID_MODES else "auto"

        self._activity_epoch: int = 0
        self._inflight_bot_sends: Counter[tuple[int, str]] = Counter()
        self._recent_bot_sends: dict[tuple[int, str], float] = {}
        self._recent_bot_ids: set[tuple[int, int]] = set()
        self._per_chat_human_activity: dict[int, float] = {}

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def activity_epoch(self) -> int:
        """Monotonically incremented on every human activity event."""
        return self._activity_epoch

    def set_mode(self, mode: str) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {self.VALID_MODES}")
        self._mode = mode
        self.storage.set_state("activity_mode", mode)
        if mode == "force_on":
            # Also advance idle clock so switching back to auto later stays consistent
            self._last_human_activity_at = self._clock() - self.idle_activation_seconds - 1.0
            self._last_activity_reason = "manual_force_on"
        logger.info("Assistant activity mode changed to %s", mode)

    def force_activate_now(self) -> None:
        """Immediately make the bot active in auto mode (useful for testing or '/ai on')."""
        self._mode = "auto"
        self.storage.set_state("activity_mode", "auto")
        self._last_human_activity_at = self._clock() - self.idle_activation_seconds - 1.0
        self._last_activity_reason = "manual_activate"
        logger.info("Bot manually armed into ACTIVE state (auto mode)")

    def record_human_activity(
        self,
        reason: str,
        *,
        chat_id: int | None = None,
        is_private_user_chat: bool = False,
    ) -> None:
        """Record that Matin read a chat or sent/edited a manual message."""
        now = self._clock()
        self._last_human_activity_at = now
        self._last_activity_reason = reason
        self._activity_epoch += 1

        if chat_id is not None:
            self._per_chat_human_activity[chat_id] = now
            if is_private_user_chat:
                self.storage.mark_human_interaction(chat_id, now=now)

        logger.info(
            "Human activity detected (%s, chat_id=%s) -> bot standby for %.0fs",
            reason,
            chat_id,
            self.idle_activation_seconds,
        )

    def get_chat_last_human_activity(self, chat_id: int) -> float | None:
        return self._per_chat_human_activity.get(chat_id)

    def is_bot_active(self) -> bool:
        if self._mode == "force_off":
            return False
        if self._mode == "force_on":
            return True
        idle = self._clock() - self._last_human_activity_at
        return idle >= self.idle_activation_seconds

    def get_status(self) -> ActivityStatus:
        now = self._clock()
        idle = max(0.0, now - self._last_human_activity_at)
        remaining = max(0.0, self.idle_activation_seconds - idle)
        return ActivityStatus(
            mode=self._mode,
            is_bot_active=self.is_bot_active(),
            idle_seconds=idle,
            remaining_seconds=remaining,
            last_activity_at=self._last_human_activity_at,
            last_activity_reason=self._last_activity_reason,
        )

    # ------------------------------------------------------------------
    # Bot-outgoing send guard (eliminates Telethon outgoing race conditions)
    # ------------------------------------------------------------------

    def _prune_recent_sends(self, now: float) -> None:
        expired = [k for k, ts in self._recent_bot_sends.items() if now - ts > 30.0]
        for k in expired:
            self._recent_bot_sends.pop(k, None)

    @contextmanager
    def track_bot_send(self, chat_id: int, text: str) -> Iterator[None]:
        """Wrap every `client.send_message` call made by the bot."""
        key = (chat_id, _normalize_signature(text))
        self._inflight_bot_sends[key] += 1
        try:
            yield
        finally:
            self._inflight_bot_sends[key] -= 1
            if self._inflight_bot_sends[key] <= 0:
                self._inflight_bot_sends.pop(key, None)
            now = self._clock()
            self._recent_bot_sends[key] = now
            self._prune_recent_sends(now)

    def register_bot_sent_message(
        self,
        chat_id: int,
        message_id: int,
        *,
        kind: str = "reply",
    ) -> None:
        self._recent_bot_ids.add((chat_id, message_id))
        self.storage.record_bot_message(
            chat_id=chat_id,
            message_id=message_id,
            kind=kind,
            now=self._clock(),
        )

    def is_bot_outgoing_message(
        self,
        chat_id: int,
        message_id: int | None,
        text: str | None,
    ) -> bool:
        """Return True if an outgoing Telegram message was produced by this bot."""
        if message_id is not None:
            if (chat_id, message_id) in self._recent_bot_ids:
                return True
            if self.storage.is_bot_message(chat_id, message_id):
                return True

        key = (chat_id, _normalize_signature(text))
        if self._inflight_bot_sends.get(key, 0) > 0:
            return True

        now = self._clock()
        self._prune_recent_sends(now)
        if key in self._recent_bot_sends:
            return True

        if text and text.lstrip().startswith(self.bot_emoji_prefix):
            return True

        return False
