"""Reply generator: combines Matin's knowledge, intimacy profile, intro rule, and ⚡ formatting."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from src.ai_client import DeepSeekFastAPIClient, ImageAttachment, extract_json_object, strip_think_tags
from src.config import Settings, render_template
from src.storage import ContactProfile

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ContextMessage:
    role: str  # "owner" | "assistant" | "contact"
    text: str
    media_label: str | None = None


@dataclass(slots=True)
class IncomingTurn:
    text_parts: list[str] = field(default_factory=list)
    images: list[ImageAttachment] = field(default_factory=list)
    other_media_labels: list[str] = field(default_factory=list)

    def combined_user_text(self) -> str:
        lines: list[str] = []
        if self.images:
            count = len(self.images)
            label = "یک تصویر ارسال کرده است" if count == 1 else f"{count} تصویر ارسال کرده است"
            lines.append(f"[مخاطب {label}؛ تصویر ضمیمه همین درخواست است و باید آن را تحلیل کنی]")
        for media in self.other_media_labels:
            lines.append(
                f"[مخاطب یک {media} فرستاده است؛ توجه کن نسخه بتا فعلاً فقط متن و عکس را می‌خواند]"
            )
        cleaned_texts = [t.strip() for t in self.text_parts if t and t.strip()]
        if cleaned_texts:
            lines.append("\n".join(cleaned_texts))
        return "\n".join(lines).strip()

    def fallback_topic_summary(self) -> str:
        parts: list[str] = []
        if self.images:
            parts.append("ارسال عکس" if len(self.images) == 1 else f"ارسال {len(self.images)} عکس")
        if self.other_media_labels:
            parts.append("، ".join(self.other_media_labels))
        joined = " ".join(t.strip() for t in self.text_parts if t and t.strip())
        if joined:
            snippet = joined if len(joined) <= 140 else joined[:137] + "..."
            parts.append(f"«{snippet}»")
        return " - ".join(parts) if parts else "پیام جدید در پیوی"


@dataclass(slots=True)
class GeneratedReply:
    chunks: list[str]
    raw_reply: str
    summary_topic: str
    summary_reply: str
    included_intro: bool


def build_intro_text(owner_name: str, emoji: str) -> str:
    return (
        f"{owner_name} الان آفلاینه و من نسخه بتای دستیار هوش مصنوعی درحال توسعه‌اش هستم. "
        f"پیام‌های من با ایموجی {emoji} مشخص میشن و تا وقتی {owner_name} نیست می‌تونم کمکت کنم."
    )


def strip_leading_emoji(text: str, emoji: str) -> str:
    cleaned = text.strip()
    pattern = re.compile(rf"^(?:{re.escape(emoji)}\s*)+")
    return pattern.sub("", cleaned).strip()


def split_with_prefix(text: str, *, prefix: str, max_length: int = 3900) -> list[str]:
    """Guarantee every outgoing message chunk starts with `⚡ ` and fits Telegram limits."""
    body = strip_leading_emoji(text, prefix.strip())
    if not body:
        return []

    effective_prefix = f"{prefix.strip()} "
    max_body = max(200, max_length - len(effective_prefix))

    if len(body) <= max_body:
        return [f"{effective_prefix}{body}"]

    chunks: list[str] = []
    remaining = body
    while remaining:
        if len(remaining) <= max_body:
            chunks.append(f"{effective_prefix}{remaining.strip()}")
            break
        # Prefer splitting at paragraph, then newline, then space
        split_at = remaining.rfind("\n\n", 0, max_body)
        if split_at < max_body // 3:
            split_at = remaining.rfind("\n", 0, max_body)
        if split_at < max_body // 3:
            split_at = remaining.rfind(" ", 0, max_body)
        if split_at <= 0:
            split_at = max_body
        piece = remaining[:split_at].strip()
        if piece:
            chunks.append(f"{effective_prefix}{piece}")
        remaining = remaining[split_at:].strip()

    return chunks


def _already_contains_intro(reply_text: str) -> bool:
    """Detect if the model already wrote the beta/offline intro on its own."""
    normalized = reply_text.replace("‌", " ").replace("آ", "ا")
    has_offline = "افلاین" in normalized
    has_beta_ai = ("بتا" in normalized) and ("دستیار" in normalized or "هوش مصنوعی" in normalized)
    return has_offline and has_beta_ai


def format_final_reply_chunks(
    reply_body: str,
    *,
    owner_name: str,
    emoji: str,
    include_intro: bool,
) -> list[str]:
    cleaned_body = strip_leading_emoji(reply_body, emoji)
    if include_intro and not _already_contains_intro(cleaned_body):
        intro = build_intro_text(owner_name, emoji)
        full_text = f"{intro}\n\n{cleaned_body}" if cleaned_body else intro
    else:
        full_text = cleaned_body
    return split_with_prefix(full_text, prefix=emoji)


class AssistantResponder:
    """Generates tone-aware, knowledge-grounded replies + Saved Messages summaries."""

    def __init__(self, settings: Settings, ai_client: DeepSeekFastAPIClient) -> None:
        self.settings = settings
        self.ai_client = ai_client

    def _build_system_prompt(
        self,
        profile: ContactProfile,
        *,
        include_intro: bool,
    ) -> str:
        if include_intro:
            first_msg_note = (
                "این اولین پیام تو به این مخاطب در این نوبت آفلاین بودن است. "
                "سیستم متن معرفی (آفلاین بودن متین، نسخه بتا بودن دستیار و ایموجی ⚡) را "
                "به‌صورت خودکار در ابتدای پیام قرار می‌دهد؛ بنابراین دیگر معرفی تکراری ننویس "
                "و مستقیم و خوش‌برخورد پاسخ اصلی و کارراه‌انداز را به پیام مخاطب بده."
            )
        else:
            first_msg_note = (
                "قبلاً در همین نوبت آفلاین بودن خودت را به این مخاطب معرفی کرده‌ای؛ "
                "دوباره خودت را معرفی نکن و مستقیم و طبیعی ادامه گفتگو را جواب بده."
            )

        template = self.settings.load_reply_prompt()
        return render_template(
            template,
            {
                "OWNER_NAME": self.settings.owner_name,
                "OWNER_ENGLISH_NAME": self.settings.owner_english_name,
                "INTIMACY_SCORE": str(profile.intimacy_score),
                "RELATIONSHIP_GUESS": profile.relationship_guess,
                "ADDRESSING_STYLE": profile.addressing_style,
                "VIBE_NOTES": profile.vibe_notes,
                "TONE_INSTRUCTION": profile.tone_instruction,
                "IS_FIRST_MESSAGE_NOTE": first_msg_note,
                "ABOUT_MATIN": self.settings.load_knowledge(),
            },
        )

    def _build_chat_messages(
        self,
        *,
        system_prompt: str,
        contact_name: str,
        recent_context: list[ContextMessage],
        incoming_turn: IncomingTurn,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

        # Provide recent conversation history as a compact context block before the latest turn
        if recent_context:
            context_lines: list[str] = []
            for item in recent_context:
                if item.role == "owner":
                    speaker = self.settings.owner_name
                elif item.role == "assistant":
                    speaker = f"دستیار {self.settings.bot_emoji_prefix}"
                else:
                    speaker = contact_name or "مخاطب"

                body = (item.text or "").strip()
                if item.media_label and body:
                    content = f"[{item.media_label}] {body}"
                elif item.media_label:
                    content = f"[{item.media_label}]"
                else:
                    content = body
                if content:
                    context_lines.append(f"[{speaker}]: {content}")

            if context_lines:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"خلاصه پیام‌های اخیر چت با «{contact_name or 'مخاطب'}» "
                            f"(فقط برای درک زمینه مکالمه):\n" + "\n".join(context_lines)
                        ),
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": "متوجه زمینه مکالمه شدم. پیام جدید مخاطب را بفرست تا طبق قوانین و فقط با JSON پاسخ بدهم.",
                    }
                )

        latest_text = incoming_turn.combined_user_text()
        if not latest_text:
            latest_text = "مخاطب پیام جدیدی ارسال کرده است."

        messages.append(
            {
                "role": "user",
                "content": (
                    f"پیام جدید از «{contact_name or 'مخاطب'}»:\n{latest_text}\n\n"
                    "پاسخ را دقیقاً در قالب JSON خواسته شده برگردان."
                ),
            }
        )
        return messages

    async def generate_reply(
        self,
        *,
        profile: ContactProfile,
        contact_name: str,
        recent_context: list[ContextMessage],
        incoming_turn: IncomingTurn,
        include_intro: bool,
    ) -> GeneratedReply:
        system_prompt = self._build_system_prompt(profile, include_intro=include_intro)
        messages = self._build_chat_messages(
            system_prompt=system_prompt,
            contact_name=contact_name,
            recent_context=recent_context,
            incoming_turn=incoming_turn,
        )

        raw_output = await self.ai_client.chat(
            messages,
            images=incoming_turn.images if incoming_turn.images else None,
            temperature=0.5,
        )

        parsed = extract_json_object(raw_output)
        if parsed and isinstance(parsed.get("reply"), str) and parsed["reply"].strip():
            reply_body = strip_think_tags(parsed["reply"])
            summary_topic = (
                parsed["summary_topic"].strip()
                if isinstance(parsed.get("summary_topic"), str)
                and parsed["summary_topic"].strip()
                else incoming_turn.fallback_topic_summary()
            )
            summary_reply = (
                parsed["summary_reply"].strip()
                if isinstance(parsed.get("summary_reply"), str)
                and parsed["summary_reply"].strip()
                else _truncate(reply_body, 180)
            )
        else:
            # Graceful fallback if the custom DeepSeek model returned plain text instead of JSON
            reply_body = strip_think_tags(raw_output).strip()
            if not reply_body:
                reply_body = (
                    f"پیامت رو دریافت کردم. به محض اینکه {self.settings.owner_name} "
                    "آنلاین بشه براش می‌فرستم تا سریع جوابت رو بده."
                )
            summary_topic = incoming_turn.fallback_topic_summary()
            summary_reply = _truncate(reply_body, 180)

        chunks = format_final_reply_chunks(
            reply_body,
            owner_name=self.settings.owner_name,
            emoji=self.settings.bot_emoji_prefix,
            include_intro=include_intro,
        )
        if not chunks:
            fallback_msg = (
                f"پیامت رو گرفتم و برای {self.settings.owner_name} یادداشت کردم تا وقتی برگشت ببینه."
            )
            chunks = format_final_reply_chunks(
                fallback_msg,
                owner_name=self.settings.owner_name,
                emoji=self.settings.bot_emoji_prefix,
                include_intro=include_intro,
            )

        return GeneratedReply(
            chunks=chunks,
            raw_reply=reply_body,
            summary_topic=summary_topic,
            summary_reply=summary_reply,
            included_intro=include_intro,
        )


def _truncate(text: str, limit: int) -> str:
    single = " ".join(text.split())
    if len(single) <= limit:
        return single
    return single[: limit - 3] + "..."
