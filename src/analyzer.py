"""Contact intimacy & relationship tone analyzer using Matin's exact base prompt."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

from src.ai_client import DeepSeekFastAPIClient, extract_json_object
from src.config import Settings, render_template
from src.storage import AssistantStorage, ContactProfile

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HistoryEntry:
    sender_is_owner: bool
    text: str
    media_label: str | None = None

    def format_line(self, owner_name: str, contact_name: str) -> str:
        speaker = owner_name if self.sender_is_owner else contact_name
        body = (self.text or "").strip()
        if self.media_label and body:
            content = f"[{self.media_label}] {body}"
        elif self.media_label:
            content = f"[{self.media_label}]"
        else:
            content = body
        # Keep single line per message for clean transcript parsing
        content = " ".join(content.splitlines()).strip()
        return f"[{speaker}]: {content}" if content else ""


def build_default_profile(
    *,
    user_id: int,
    display_name: str,
    username: str | None,
    source_message_count: int = 0,
    now: float | None = None,
) -> ContactProfile:
    """Fallback profile for brand-new or short/formal chats (Level 1)."""
    return ContactProfile(
        user_id=user_id,
        display_name=display_name,
        username=username,
        intimacy_score=1,
        relationship_guess="ناشناس",
        addressing_style="محترمانه و رسمی",
        vibe_notes="تاریخچه مکالمه کافی وجود ندارد یا مکالمه رسمی است.",
        tone_instruction="با لحن محترمانه، رسمی و حرفه‌ای پاسخ بده و ادای متین را درنیاور.",
        analyzed_at=time.time() if now is None else now,
        source_message_count=source_message_count,
    )


def format_history_transcript(
    entries: list[HistoryEntry],
    *,
    owner_name: str,
    contact_name: str,
    max_chars: int = 12000,
) -> str:
    """Format up to 100 chronological messages while keeping prompt size bounded."""
    lines: list[str] = []
    for entry in entries:
        line = entry.format_line(owner_name=owner_name, contact_name=contact_name)
        if line:
            lines.append(line)

    if not lines:
        return "(تاریخچه مکالمه قبلی وجود ندارد)"

    # Keep the newest messages if total exceeds max_chars
    kept: list[str] = []
    total = 0
    for line in reversed(lines):
        if kept and total + len(line) + 1 > max_chars:
            break
        kept.append(line)
        total += len(line) + 1
    kept.reverse()
    return "\n".join(kept)


def parse_intimacy_json(
    raw_response: str,
    *,
    user_id: int,
    display_name: str,
    username: str | None,
    source_message_count: int,
    owner_message_count: int,
    now: float | None = None,
) -> ContactProfile | None:
    """Parse and sanitize the LLM's intimacy analysis JSON."""
    data = extract_json_object(raw_response)
    if data is None:
        return None

    raw_score = data.get("intimacy_score", 1)
    try:
        score = int(round(float(raw_score)))
    except (TypeError, ValueError):
        score = 1
    score = max(1, min(5, score))

    # Enforce prompt rule: if fewer than 5 messages and no owner messages, keep conservative (1 or 2)
    if source_message_count < 5 and owner_message_count == 0 and score > 2:
        score = 2

    def _clean_str(key: str, default: str) -> str:
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        return default

    return ContactProfile(
        user_id=user_id,
        display_name=display_name,
        username=username,
        intimacy_score=score,
        relationship_guess=_clean_str("relationship_guess", "ناشناس"),
        addressing_style=_clean_str("addressing_style", "محترمانه"),
        vibe_notes=_clean_str("vibe_notes", "مکالمه عادی"),
        tone_instruction=_clean_str(
            "tone_instruction",
            "محترمانه و کمک‌کننده پاسخ بده بدون اینکه ادای متین را دربیاوری.",
        ),
        analyzed_at=time.time() if now is None else now,
        source_message_count=source_message_count,
    )


class RelationshipAnalyzer:
    """Analyzes and caches Matin's relationship intimacy with each PV contact."""

    def __init__(
        self,
        settings: Settings,
        storage: AssistantStorage,
        ai_client: DeepSeekFastAPIClient,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.ai_client = ai_client
        self._clock = clock or time.time

    def get_cached_if_fresh(self, user_id: int) -> ContactProfile | None:
        profile = self.storage.get_profile(user_id)
        if self.storage.is_profile_fresh(
            profile,
            ttl_hours=self.settings.profile_cache_ttl_hours,
            now=self._clock(),
        ):
            return profile
        return None

    async def analyze_contact(
        self,
        *,
        user_id: int,
        display_name: str,
        username: str | None,
        history: list[HistoryEntry],
        force_refresh: bool = False,
    ) -> ContactProfile:
        """Return cached intimacy profile or run the exact Persian base prompt over last 100 msgs."""
        now = self._clock()
        if not force_refresh:
            cached = self.get_cached_if_fresh(user_id)
            if cached is not None:
                return cached

        non_empty = [
            entry
            for entry in history
            if (entry.text and entry.text.strip()) or entry.media_label
        ]
        owner_count = sum(1 for entry in non_empty if entry.sender_is_owner)

        # If there are literally no prior messages at all, save an API round-trip with Level 1 default
        if not non_empty:
            profile = build_default_profile(
                user_id=user_id,
                display_name=display_name,
                username=username,
                source_message_count=0,
                now=now,
            )
            self.storage.save_profile(profile)
            return profile

        transcript = format_history_transcript(
            non_empty[-self.settings.intimacy_history_limit :],
            owner_name=self.settings.owner_name,
            contact_name=display_name or "مخاطب",
        )

        prompt_template = self.settings.load_intimacy_prompt()
        full_prompt = render_template(
            prompt_template,
            {"LAST_100_MESSAGES": transcript},
        )

        try:
            raw_reply = await self.ai_client.chat(
                [{"role": "user", "content": full_prompt}],
                temperature=0.2,
            )
            profile = parse_intimacy_json(
                raw_reply,
                user_id=user_id,
                display_name=display_name,
                username=username,
                source_message_count=len(non_empty),
                owner_message_count=owner_count,
                now=now,
            )
        except Exception as exc:
            logger.warning("Intimacy analysis failed for user %s: %s", user_id, exc)
            profile = None

        if profile is None:
            logger.warning(
                "Falling back to default intimacy profile (score=1) for user %s", user_id
            )
            profile = build_default_profile(
                user_id=user_id,
                display_name=display_name,
                username=username,
                source_message_count=len(non_empty),
                now=now,
            )

        self.storage.save_profile(profile)
        logger.info(
            "Analyzed contact %s (%s): score=%d/5, relation=%s",
            display_name,
            user_id,
            profile.intimacy_score,
            profile.relationship_guess,
        )
        return profile
