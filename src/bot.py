"""Main Telegram Userbot orchestrator built on Telethon.

Hard guarantees enforced by architecture:
1. NEVER initiates any chat (replies strictly to incoming PV trigger events).
2. NEVER replies in groups, supergroups, channels, bots, or Telegram service chats.
3. NEVER marks incoming messages as read (`send_read_acknowledge` is never called).
4. Detects Matin's online/active state via read receipts (`UpdateReadHistoryInbox` /
   `UpdateReadChannelInbox`) and manual outgoing messages/edits, activating only after
   7 minutes (configurable) of continuous inactivity.
5. Drops messages arriving while Matin is online — never replies to them later.
6. Downloads photos sent in PV and sends them to the custom FastAPI DeepSeek API.
7. Prefixes every outgoing assistant message with ⚡ and sends the offline/beta intro
   on the first reply of each offline session.
8. Logs every handled conversation to Saved Messages (`me`).
"""

from __future__ import annotations

import asyncio
import logging
import mimetypes
from dataclasses import dataclass, field
from typing import Any

from telethon import TelegramClient, events, utils
from telethon.tl import types as tl_types

from src.activity import ActivityTracker
from src.ai_client import DeepSeekFastAPIClient, ImageAttachment
from src.analyzer import HistoryEntry, RelationshipAnalyzer
from src.config import Settings
from src.responder import AssistantResponder, ContextMessage, IncomingTurn
from src.saved_logger import SavedMessagesLogger
from src.storage import AssistantStorage

logger = logging.getLogger(__name__)

TELEGRAM_SERVICE_USER_ID = 777000


@dataclass(slots=True)
class PendingBatch:
    user_id: int
    contact_name: str
    username: str | None
    first_trigger_message_id: int
    trigger_message_id: int
    activity_epoch: int
    turn: IncomingTurn = field(default_factory=IncomingTurn)
    timer_task: asyncio.Task[None] | None = None
    first_received_at: float = 0.0


def format_user_display_name(user: tl_types.User) -> str:
    parts = [p for p in (user.first_name, user.last_name) if p]
    if parts:
        return " ".join(parts).strip()
    if user.username:
        return f"@{user.username}"
    return f"User {user.id}"


def describe_non_photo_media(message: Any) -> str | None:
    if getattr(message, "voice", None):
        return "ویس"
    if getattr(message, "video_note", None):
        return "ویدیو مسیج"
    if getattr(message, "video", None):
        return "ویدیو"
    if getattr(message, "audio", None):
        return "فایل صوتی"
    if getattr(message, "sticker", None):
        return "استیکر"
    if getattr(message, "gif", None):
        return "گیف"
    if getattr(message, "contact", None):
        return "مخاطب"
    if getattr(message, "geo", None):
        return "لوکیشن"
    if getattr(message, "document", None):
        return "فایل"
    return None


def is_image_document(message: Any) -> tuple[bool, str, str]:
    """Check if a Telegram document attachment is an image file."""
    doc = getattr(message, "document", None)
    if doc is None:
        return False, "", ""
    mime = getattr(doc, "mime_type", "") or ""
    if not mime.lower().startswith("image/"):
        return False, "", ""
    # Skip animated/sticker webp documents when handled as stickers
    if getattr(message, "sticker", None):
        return False, "", ""
    filename = "image"
    for attr in getattr(doc, "attributes", []) or []:
        if isinstance(attr, tl_types.DocumentAttributeFilename) and attr.file_name:
            filename = attr.file_name
            break
    if "." not in filename:
        ext = mimetypes.guess_extension(mime) or ".jpg"
        filename = f"{filename}{ext}"
    return True, mime.lower(), filename


class TelegramPersonalAI:
    """Coordinates Telethon events, presence tracking, analysis, AI replies, and logging."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

        self.storage = AssistantStorage(settings.db_path)
        self.activity = ActivityTracker(
            self.storage,
            idle_activation_seconds=settings.idle_activation_seconds,
            bot_emoji_prefix=settings.bot_emoji_prefix,
            start_active=settings.start_active,
        )
        self.ai_client = DeepSeekFastAPIClient(settings)
        self.analyzer = RelationshipAnalyzer(settings, self.storage, self.ai_client)
        self.responder = AssistantResponder(settings, self.ai_client)

        proxy_tuple = settings.proxy.to_telethon_proxy()
        self.client = TelegramClient(
            str(settings.telegram_session_name),
            settings.telegram_api_id,
            settings.telegram_api_hash,
            proxy=proxy_tuple,
        )
        self._me_id: int = 0
        self._saved_logger: SavedMessagesLogger | None = None
        self._pending_batches: dict[int, PendingBatch] = {}
        self._user_locks: dict[int, asyncio.Lock] = {}

    def _get_user_lock(self, user_id: int) -> asyncio.Lock:
        lock = self._user_locks.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            self._user_locks[user_id] = lock
        return lock

    async def start(self) -> None:
        await self.client.start()
        me = await self.client.get_me()
        self._me_id = int(me.id)
        self._saved_logger = SavedMessagesLogger(
            client=self.client,
            me_id=self._me_id,
            activity=self.activity,
            emoji=self.settings.bot_emoji_prefix,
        )

        self._register_handlers()

        status = self.activity.get_status()
        logger.info(
            "Logged in as %s (id=%s). Mode=%s | BotActive=%s | IdleThreshold=%.1fm | Endpoint=%s",
            format_user_display_name(me),
            self._me_id,
            status.mode,
            status.is_bot_active,
            self.settings.idle_activation_minutes,
            self.settings.ai_endpoint_url,
        )
        logger.info(
            "Tip: You can send '/ai status', '/ai on', '/ai off', '/ai auto', or '/ai help' in Saved Messages."
        )

    async def run_forever(self) -> None:
        try:
            await self.start()
            await self.client.run_until_disconnected()
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        for batch in list(self._pending_batches.values()):
            if batch.timer_task and not batch.timer_task.done():
                batch.timer_task.cancel()
        self._pending_batches.clear()
        await self.ai_client.close()
        if self.client.is_connected():
            await self.client.disconnect()
        self.storage.close()
        logger.info("Assistant shut down cleanly.")

    # ------------------------------------------------------------------
    # Telethon Event Registration
    # ------------------------------------------------------------------

    def _register_handlers(self) -> None:
        @self.client.on(events.Raw)
        async def on_raw_update(update: Any) -> None:
            await self._handle_raw_read_update(update)

        @self.client.on(events.NewMessage(outgoing=True))
        async def on_outgoing_message(event: events.NewMessage.Event) -> None:
            await self._handle_outgoing_message(event)

        @self.client.on(events.MessageEdited(outgoing=True))
        async def on_outgoing_edit(event: events.MessageEdited.Event) -> None:
            await self._handle_outgoing_edit(event)

        @self.client.on(events.NewMessage(incoming=True))
        async def on_incoming_message(event: events.NewMessage.Event) -> None:
            await self._handle_incoming_message(event)

    # ------------------------------------------------------------------
    # Presence / Activity Detection Handlers
    # ------------------------------------------------------------------

    async def _handle_raw_read_update(self, update: Any) -> None:
        # Matin read ("seen") a private chat or basic group
        if isinstance(update, tl_types.UpdateReadHistoryInbox):
            peer = update.peer
            if isinstance(peer, tl_types.PeerUser):
                # Ignore Saved Messages self-read updates triggered by our own logger
                if int(peer.user_id) == self._me_id:
                    return
                self.activity.record_human_activity(
                    "read_inbox_pv",
                    chat_id=int(peer.user_id),
                    is_private_user_chat=True,
                )
            else:
                chat_id = utils.get_peer_id(peer)
                self.activity.record_human_activity(
                    "read_inbox_group",
                    chat_id=chat_id,
                    is_private_user_chat=False,
                )
            self._cancel_all_pending_batches("Matin read a chat")
            return

        # Matin read ("seen") a supergroup or channel
        if isinstance(update, tl_types.UpdateReadChannelInbox):
            channel_id = int(update.channel_id)
            self.activity.record_human_activity(
                "read_channel",
                chat_id=channel_id,
                is_private_user_chat=False,
            )
            self._cancel_all_pending_batches("Matin read a channel/supergroup")
            return

    async def _handle_outgoing_message(self, event: events.NewMessage.Event) -> None:
        chat_id = int(event.chat_id) if event.chat_id is not None else 0
        raw_text = event.raw_text or ""

        # Handle Saved Messages control commands (`/ai ...`)
        if chat_id == self._me_id and raw_text.strip().lower().startswith("/ai"):
            await self._handle_saved_command(raw_text.strip())
            return

        # Ignore messages sent by this bot itself
        if self.activity.is_bot_outgoing_message(chat_id, event.id, raw_text):
            return

        # Otherwise: Matin manually sent a message somewhere -> mark ACTIVE!
        is_private_other = bool(event.is_private and chat_id != self._me_id)
        self.activity.record_human_activity(
            "manual_outgoing_message",
            chat_id=chat_id,
            is_private_user_chat=is_private_other,
        )
        self._cancel_all_pending_batches("Matin sent a manual message")

    async def _handle_outgoing_edit(self, event: events.MessageEdited.Event) -> None:
        chat_id = int(event.chat_id) if event.chat_id is not None else 0
        if self.activity.is_bot_outgoing_message(chat_id, event.id, event.raw_text):
            return
        is_private_other = bool(event.is_private and chat_id != self._me_id)
        self.activity.record_human_activity(
            "manual_message_edit",
            chat_id=chat_id,
            is_private_user_chat=is_private_other,
        )
        self._cancel_all_pending_batches("Matin edited a message")

    def _cancel_all_pending_batches(self, reason: str) -> None:
        if not self._pending_batches:
            return
        logger.info("Cancelling %d pending PV batch(es): %s", len(self._pending_batches), reason)
        for batch in list(self._pending_batches.values()):
            if batch.timer_task and not batch.timer_task.done():
                batch.timer_task.cancel()
        self._pending_batches.clear()

    # ------------------------------------------------------------------
    # Saved Messages Control Commands (`/ai ...`)
    # ------------------------------------------------------------------

    async def _send_saved_command_reply(self, text: str) -> None:
        formatted = f"{self.settings.bot_emoji_prefix} {text}"
        with self.activity.track_bot_send(self._me_id, formatted):
            sent = await self.client.send_message("me", formatted, link_preview=False)
        if sent is not None and getattr(sent, "id", None) is not None:
            self.activity.register_bot_sent_message(
                self._me_id,
                int(sent.id),
                kind="command_reply",
            )

    async def _handle_saved_command(self, raw_command: str) -> None:
        parts = raw_command.split()
        sub = parts[1].lower() if len(parts) > 1 else "status"

        if sub == "status":
            st = self.activity.get_status()
            state_fa = "روشن (آماده پاسخگویی)" if st.is_bot_active else "خاموش / استندبای (شما آنلاین هستید)"
            remaining_min = st.remaining_seconds / 60.0
            idle_min = st.idle_seconds / 60.0
            msg = (
                f"وضعیت دستیار: {state_fa}\n"
                f"حالت: {st.mode}\n"
                f"مدت عدم فعالیت شما: {idle_min:.1f} دقیقه\n"
                f"زمان تا روشن شدن خودکار: {remaining_min:.1f} دقیقه\n"
                f"آخرین فعالیت ثبت‌شده: {st.last_activity_reason}\n"
                f"تعداد مخاطبین تحلیل‌شده: {self.storage.count_profiles()}"
            )
            await self._send_saved_command_reply(msg)
            return

        if sub == "on":
            self.activity.force_activate_now()
            await self._send_saved_command_reply(
                "دستیار همین الان روشن شد (در حالت auto). به محض اینکه جایی رو سین بزنی یا پیام بدی دوباره ۷ دقیقه استندبای میشه."
            )
            return

        if sub == "force_on":
            self.activity.set_mode("force_on")
            await self._send_saved_command_reply(
                "حالت force_on فعال شد (حتی اگر سین بزنی هم روشن می‌مونه تا وقتی /ai auto یا /ai off بزنی)."
            )
            return

        if sub == "off":
            self.activity.set_mode("force_off")
            self._cancel_all_pending_batches("Manual /ai off")
            await self._send_saved_command_reply("دستیار کاملاً خاموش شد. برای بازگشت به حالت خودکار بزن: /ai auto")
            return

        if sub == "auto":
            self.activity.set_mode("auto")
            self.activity.record_human_activity("manual_auto_reset")
            await self._send_saved_command_reply(
                f"حالت خودکار فعال شد (پس از {self.settings.idle_activation_minutes:g} دقیقه عدم فعالیت روشن میشه)."
            )
            return

        if sub == "reset" and len(parts) >= 3:
            target = parts[2].strip()
            try:
                if target.isdigit():
                    uid = int(target)
                else:
                    entity = await self.client.get_entity(target)
                    uid = int(entity.id)
                self.storage.reset_contact(uid)
                await self._send_saved_command_reply(
                    f"پروفایل صمیمیت و وضعیت پیام اول برای کاربر {uid} ریست شد."
                )
            except Exception as exc:
                await self._send_saved_command_reply(f"نتونستم کاربر {target} رو پیدا کنم: {exc}")
            return

        help_text = (
            "دستورات کنترل دستیار (در سیو مسیج):\n"
            "• /ai status — نمایش وضعیت فعلی و تایمر ۷ دقیقه\n"
            "• /ai on — روشن کردن فوری دستیار (همچنان با فعالیت بعدی خودکار خاموش میشه)\n"
            "• /ai off — خاموش کردن کامل دستیار\n"
            "• /ai auto — بازگشت به حالت خودکار ۷ دقیقه‌ای\n"
            "• /ai force_on — روشن اجباری (فقط برای تست)\n"
            "• /ai reset <user_id|@username> — پاک کردن کش تحلیل رابطه یک مخاطب"
        )
        await self._send_saved_command_reply(help_text)

    # ------------------------------------------------------------------
    # Incoming Private Message Handling (PVs Only!)
    # ------------------------------------------------------------------

    async def _handle_incoming_message(self, event: events.NewMessage.Event) -> None:
        # 1. STRICT PV-ONLY CHECK
        if not event.is_private or event.out:
            return

        # Ignore pure service actions (e.g., screenshot notice, call log, chat clear)
        if getattr(event.message, "action", None) is not None:
            return

        # 2. STRICT ONLINE CHECK — messages arriving while Matin is online are DROPPED
        if not self.activity.is_bot_active():
            logger.debug(
                "Ignored incoming PV msg %s from chat %s because Matin is active/standby.",
                event.id,
                event.chat_id,
            )
            return

        # 3. STRICT HUMAN-USER CHECK (no bots, no Telegram 777000, no self, no deleted)
        sender = await event.get_sender()
        if not isinstance(sender, tl_types.User):
            return
        if (
            sender.is_self
            or sender.bot
            or sender.deleted
            or sender.support
            or int(sender.id) in {self._me_id, TELEGRAM_SERVICE_USER_ID}
        ):
            return

        user_id = int(sender.id)
        if user_id in self.settings.blocked_user_ids:
            logger.info("Skipping blocked user_id=%s", user_id)
            return

        # 4. Extract text, photos (downloaded for AI analysis), and other media tags
        text = (event.raw_text or "").strip()
        image_attachment = await self._extract_image_if_present(event)
        other_media = None if image_attachment is not None else describe_non_photo_media(event.message)

        if not text and image_attachment is None and other_media is None:
            return

        contact_name = format_user_display_name(sender)
        username = sender.username
        loop = asyncio.get_running_loop()
        now_mono = loop.time()

        batch = self._pending_batches.get(user_id)
        if batch is None:
            batch = PendingBatch(
                user_id=user_id,
                contact_name=contact_name,
                username=username,
                first_trigger_message_id=int(event.id),
                trigger_message_id=int(event.id),
                activity_epoch=self.activity.activity_epoch,
                first_received_at=now_mono,
            )
            self._pending_batches[user_id] = batch
        else:
            batch.trigger_message_id = int(event.id)

        if text:
            batch.turn.text_parts.append(text)
        if image_attachment is not None:
            batch.turn.images.append(image_attachment)
        if other_media is not None:
            batch.turn.other_media_labels.append(other_media)

        # Debounce rapid burst messages from the same person (capped at 12s max wait)
        if batch.timer_task and not batch.timer_task.done():
            batch.timer_task.cancel()

        elapsed = now_mono - batch.first_received_at
        remaining_cap = max(0.5, 12.0 - elapsed)
        delay = min(self.settings.message_debounce_seconds, remaining_cap)
        batch.timer_task = asyncio.create_task(self._flush_batch_after_delay(user_id, delay))

    async def _extract_image_if_present(
        self, event: events.NewMessage.Event
    ) -> ImageAttachment | None:
        message = event.message
        mime_type = "image/jpeg"
        filename = f"photo_{event.id}.jpg"
        is_image = False

        if getattr(message, "photo", None) is not None:
            is_image = True
        else:
            doc_is_img, doc_mime, doc_name = is_image_document(message)
            if doc_is_img:
                is_image = True
                mime_type = doc_mime
                filename = doc_name

        if not is_image:
            return None

        try:
            raw_bytes = await self.client.download_media(message, file=bytes)
            if not raw_bytes or not isinstance(raw_bytes, (bytes, bytearray)):
                return None
            if len(raw_bytes) > self.settings.max_image_size_bytes:
                logger.warning(
                    "Image from user %s exceeds max size (%d bytes > %d bytes); skipping image bytes.",
                    event.chat_id,
                    len(raw_bytes),
                    self.settings.max_image_size_bytes,
                )
                return None
            return ImageAttachment(
                data=bytes(raw_bytes),
                mime_type=mime_type,
                filename=filename,
            )
        except Exception as exc:
            logger.warning("Failed to download photo from msg %s: %s", event.id, exc)
            return None

    async def _flush_batch_after_delay(self, user_id: int, delay: float) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        batch = self._pending_batches.pop(user_id, None)
        if batch is None:
            return

        lock = self._get_user_lock(user_id)
        async with lock:
            await self._process_batch(batch)

    async def _fetch_chat_histories(
        self,
        user_id: int,
        *,
        exclude_trigger_id: int,
    ) -> tuple[list[HistoryEntry], list[ContextMessage]]:
        """Fetch last 100 messages once for both intimacy analysis (no bot msgs) and context."""
        bot_ids = self.storage.get_bot_message_ids_for_chat(user_id)
        limit = max(self.settings.intimacy_history_limit + 25, self.settings.reply_context_messages + 10)

        raw_messages = await self.client.get_messages(user_id, limit=limit)
        # Reverse to chronological order (oldest -> newest)
        chronological = list(reversed(raw_messages))

        intimacy_entries: list[HistoryEntry] = []
        context_entries: list[ContextMessage] = []

        for msg in chronological:
            if getattr(msg, "action", None) is not None:
                continue

            msg_id = int(msg.id)
            text = (getattr(msg, "raw_text", None) or "").strip()
            is_out = bool(getattr(msg, "out", False))
            is_bot = is_out and (
                msg_id in bot_ids
                or text.lstrip().startswith(self.settings.bot_emoji_prefix)
            )

            media_label: str | None = None
            if getattr(msg, "photo", None) is not None or is_image_document(msg)[0]:
                media_label = "عکس"
            else:
                media_label = describe_non_photo_media(msg)

            if not text and not media_label:
                continue

            # For intimacy analysis: strictly exclude bot's own previous replies
            if not is_bot:
                intimacy_entries.append(
                    HistoryEntry(
                        sender_is_owner=is_out,
                        text=text,
                        media_label=media_label,
                    )
                )

            # For recent conversation context: exclude the brand-new trigger message(s) we're replying to
            if msg_id < exclude_trigger_id:
                role = "assistant" if is_bot else ("owner" if is_out else "contact")
                context_entries.append(
                    ContextMessage(
                        role=role,
                        text=text,
                        media_label=media_label,
                    )
                )

        return (
            intimacy_entries[-self.settings.intimacy_history_limit :],
            context_entries[-self.settings.reply_context_messages :],
        )

    async def _process_batch(self, batch: PendingBatch) -> None:
        # Abort immediately if Matin became active while waiting in debounce
        if (
            not self.activity.is_bot_active()
            or self.activity.activity_epoch != batch.activity_epoch
        ):
            logger.info(
                "Aborted reply to %s (%s): Matin became active before processing.",
                batch.contact_name,
                batch.user_id,
            )
            return

        logger.info(
            "Handling incoming PV from %s (%s) | images=%d | texts=%d",
            batch.contact_name,
            batch.user_id,
            len(batch.turn.images),
            len(batch.turn.text_parts),
        )

        try:
            async with self.client.action(batch.user_id, "typing"):
                intimacy_history, recent_context = await self._fetch_chat_histories(
                    batch.user_id,
                    exclude_trigger_id=batch.first_trigger_message_id,
                )

                profile = await self.analyzer.analyze_contact(
                    user_id=batch.user_id,
                    display_name=batch.contact_name,
                    username=batch.username,
                    history=intimacy_history,
                )

                include_intro = self.storage.needs_intro(
                    batch.user_id,
                    intro_cooldown_hours=self.settings.intro_cooldown_hours,
                )

                generated = await self.responder.generate_reply(
                    profile=profile,
                    contact_name=batch.contact_name,
                    recent_context=recent_context,
                    incoming_turn=batch.turn,
                    include_intro=include_intro,
                )

            # Final pre-send gate: if Matin came online while AI was thinking, DO NOT SEND!
            if (
                not self.activity.is_bot_active()
                or self.activity.activity_epoch != batch.activity_epoch
            ):
                logger.info(
                    "Aborted sending reply to %s (%s): Matin became active during AI inference.",
                    batch.contact_name,
                    batch.user_id,
                )
                return

            sent_any = await self._safe_send_pv_reply(
                user_id=batch.user_id,
                chunks=generated.chunks,
                trigger_message_id=batch.trigger_message_id,
                expected_epoch=batch.activity_epoch,
            )

            if sent_any:
                self.storage.mark_bot_reply(
                    batch.user_id,
                    included_intro=generated.included_intro,
                )
                if self._saved_logger is not None:
                    await self._saved_logger.log_interaction(
                        contact_id=batch.user_id,
                        contact_name=batch.contact_name,
                        username=batch.username,
                        profile=profile,
                        summary_topic=generated.summary_topic,
                        summary_reply=generated.summary_reply,
                        had_images=bool(batch.turn.images),
                    )
        except Exception as exc:
            logger.exception(
                "Error while replying to %s (%s): %s",
                batch.contact_name,
                batch.user_id,
                exc,
            )

    async def _safe_send_pv_reply(
        self,
        *,
        user_id: int,
        chunks: list[str],
        trigger_message_id: int,
        expected_epoch: int,
    ) -> bool:
        """Hard-guarded sender: NEVER sends without an incoming trigger & active state."""
        if trigger_message_id <= 0:
            raise RuntimeError("Refusing to initiate a chat without an incoming trigger message!")
        if user_id == self._me_id or user_id in self.settings.blocked_user_ids:
            return False

        sent_count = 0
        for chunk in chunks:
            if (
                not self.activity.is_bot_active()
                or self.activity.activity_epoch != expected_epoch
            ):
                logger.info("Stopped mid-send to user %s because Matin became active.", user_id)
                break

            with self.activity.track_bot_send(user_id, chunk):
                sent = await self.client.send_message(
                    user_id,
                    chunk,
                    link_preview=False,
                )
            if sent is not None and getattr(sent, "id", None) is not None:
                self.activity.register_bot_sent_message(
                    user_id,
                    int(sent.id),
                    kind="reply",
                )
                sent_count += 1

        return sent_count > 0
