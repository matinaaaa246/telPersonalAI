"""Saved Messages (`me`) activity reporter for Matin."""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime
from typing import Any

from src.activity import ActivityTracker
from src.storage import ContactProfile

logger = logging.getLogger(__name__)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def format_saved_message_html(
    *,
    emoji: str,
    contact_id: int,
    contact_name: str,
    username: str | None,
    profile: ContactProfile,
    summary_topic: str,
    summary_reply: str,
    had_images: bool = False,
    timestamp: datetime | None = None,
) -> str:
    """Build a clean, HTML-safe Persian summary for Matin's Saved Messages."""
    dt = timestamp or datetime.now()
    time_str = dt.strftime("%Y-%m-%d %H:%M")

    safe_name = html.escape(contact_name or str(contact_id))
    user_link = f'<a href="tg://user?id={contact_id}">{safe_name}</a>'
    if username:
        user_link += f" (@{html.escape(username)})"

    safe_relation = html.escape(profile.relationship_guess)
    safe_topic = html.escape(summary_topic.strip() or "نامشخص")
    safe_reply = html.escape(summary_reply.strip() or "پاسخ ارسال شد")
    image_badge = " 🖼 (شامل عکس)" if had_images else ""

    return (
        f"{emoji} <b>گزارش دستیار هوش مصنوعی</b>\n"
        f"👤 <b>مخاطب:</b> {user_link}\n"
        f"🤝 <b>رابطه:</b> {safe_relation} (صمیمیت: {profile.intimacy_score}/5)\n"
        f"🕐 <b>زمان:</b> {time_str}{image_badge}\n"
        f"📩 <b>پیام داده بود درمورد:</b> {safe_topic}\n"
        f"💬 <b>بهش گفتم:</b> {safe_reply}"
    )


class SavedMessagesLogger:
    """Sends structured Persian logs to Saved Messages without tripping Matin's online detector."""

    def __init__(
        self,
        *,
        client: Any,
        me_id: int,
        activity: ActivityTracker,
        emoji: str = "⚡",
    ) -> None:
        self.client = client
        self.me_id = me_id
        self.activity = activity
        self.emoji = emoji

    async def log_interaction(
        self,
        *,
        contact_id: int,
        contact_name: str,
        username: str | None,
        profile: ContactProfile,
        summary_topic: str,
        summary_reply: str,
        had_images: bool = False,
    ) -> None:
        html_text = format_saved_message_html(
            emoji=self.emoji,
            contact_id=contact_id,
            contact_name=contact_name,
            username=username,
            profile=profile,
            summary_topic=summary_topic,
            summary_reply=summary_reply,
            had_images=had_images,
        )
        # Strip HTML tags and unescape entities so signature matches Telegram's returned raw_text exactly
        plain_signature = html.unescape(_HTML_TAG_RE.sub("", html_text))
        try:
            with self.activity.track_bot_send(self.me_id, plain_signature):
                sent = await self.client.send_message(
                    "me",
                    html_text,
                    parse_mode="html",
                    link_preview=False,
                )
            if sent is not None and getattr(sent, "id", None) is not None:
                self.activity.register_bot_sent_message(
                    self.me_id,
                    int(sent.id),
                    kind="saved_log",
                )
        except Exception as exc:
            logger.error("Failed to write Saved Messages summary for user %s: %s", contact_id, exc)
