"""SQLite persistence for contact intimacy profiles, chat sessions, and bot message IDs."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ContactProfile:
    user_id: int
    display_name: str
    username: str | None
    intimacy_score: int
    relationship_guess: str
    addressing_style: str
    vibe_notes: str
    tone_instruction: str
    analyzed_at: float
    source_message_count: int


@dataclass(slots=True)
class ChatSession:
    user_id: int
    intro_sent_at: float | None = None
    last_bot_reply_at: float | None = None
    last_human_interaction_at: float | None = None


class AssistantStorage:
    """Thread-safe lightweight SQLite store."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode = WAL;

                CREATE TABLE IF NOT EXISTS contact_profiles (
                    user_id INTEGER PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    username TEXT,
                    intimacy_score INTEGER NOT NULL,
                    relationship_guess TEXT NOT NULL,
                    addressing_style TEXT NOT NULL,
                    vibe_notes TEXT NOT NULL,
                    tone_instruction TEXT NOT NULL,
                    analyzed_at REAL NOT NULL,
                    source_message_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    user_id INTEGER PRIMARY KEY,
                    intro_sent_at REAL,
                    last_bot_reply_at REAL,
                    last_human_interaction_at REAL
                );

                CREATE TABLE IF NOT EXISTS bot_sent_messages (
                    chat_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    sent_at REAL NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'reply',
                    PRIMARY KEY (chat_id, message_id)
                );

                CREATE INDEX IF NOT EXISTS idx_bot_sent_chat
                    ON bot_sent_messages (chat_id, sent_at DESC);

                CREATE TABLE IF NOT EXISTS app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Contact intimacy profiles
    # ------------------------------------------------------------------

    def get_profile(self, user_id: int) -> ContactProfile | None:
        row = self._conn.execute(
            "SELECT * FROM contact_profiles WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            return None
        return ContactProfile(
            user_id=row["user_id"],
            display_name=row["display_name"],
            username=row["username"],
            intimacy_score=row["intimacy_score"],
            relationship_guess=row["relationship_guess"],
            addressing_style=row["addressing_style"],
            vibe_notes=row["vibe_notes"],
            tone_instruction=row["tone_instruction"],
            analyzed_at=row["analyzed_at"],
            source_message_count=row["source_message_count"],
        )

    def save_profile(self, profile: ContactProfile) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO contact_profiles (
                    user_id, display_name, username, intimacy_score,
                    relationship_guess, addressing_style, vibe_notes,
                    tone_instruction, analyzed_at, source_message_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    username = excluded.username,
                    intimacy_score = excluded.intimacy_score,
                    relationship_guess = excluded.relationship_guess,
                    addressing_style = excluded.addressing_style,
                    vibe_notes = excluded.vibe_notes,
                    tone_instruction = excluded.tone_instruction,
                    analyzed_at = excluded.analyzed_at,
                    source_message_count = excluded.source_message_count
                """,
                (
                    profile.user_id,
                    profile.display_name,
                    profile.username,
                    profile.intimacy_score,
                    profile.relationship_guess,
                    profile.addressing_style,
                    profile.vibe_notes,
                    profile.tone_instruction,
                    profile.analyzed_at,
                    profile.source_message_count,
                ),
            )

    def delete_profile(self, user_id: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM contact_profiles WHERE user_id = ?", (user_id,))

    def count_profiles(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM contact_profiles").fetchone()
        return int(row["cnt"]) if row else 0

    def is_profile_fresh(
        self,
        profile: ContactProfile | None,
        ttl_hours: float,
        now: float | None = None,
    ) -> bool:
        if profile is None:
            return False
        current = time.time() if now is None else now
        if (current - profile.analyzed_at) >= ttl_hours * 3600.0:
            return False
        return True

    # ------------------------------------------------------------------
    # Per-contact offline session & first-message intro tracking
    # ------------------------------------------------------------------

    def get_session(self, user_id: int) -> ChatSession:
        row = self._conn.execute(
            "SELECT * FROM chat_sessions WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            return ChatSession(user_id=user_id)
        return ChatSession(
            user_id=row["user_id"],
            intro_sent_at=row["intro_sent_at"],
            last_bot_reply_at=row["last_bot_reply_at"],
            last_human_interaction_at=row["last_human_interaction_at"],
        )

    def needs_intro(
        self,
        user_id: int,
        intro_cooldown_hours: float,
        now: float | None = None,
    ) -> bool:
        """Return True when the bot should include the 'Matin is offline' intro."""
        session = self.get_session(user_id)
        if session.intro_sent_at is None:
            return True
        if (
            session.last_human_interaction_at is not None
            and session.last_human_interaction_at > session.intro_sent_at
        ):
            return True
        current = time.time() if now is None else now
        if (
            session.last_bot_reply_at is not None
            and (current - session.last_bot_reply_at) >= intro_cooldown_hours * 3600.0
        ):
            return True
        return False

    def mark_bot_reply(
        self,
        user_id: int,
        *,
        included_intro: bool,
        now: float | None = None,
    ) -> None:
        current = time.time() if now is None else now
        session = self.get_session(user_id)
        intro_at = current if included_intro else session.intro_sent_at
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO chat_sessions (
                    user_id, intro_sent_at, last_bot_reply_at, last_human_interaction_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    intro_sent_at = excluded.intro_sent_at,
                    last_bot_reply_at = excluded.last_bot_reply_at
                """,
                (user_id, intro_at, current, session.last_human_interaction_at),
            )

    def mark_human_interaction(self, user_id: int, now: float | None = None) -> None:
        """Record that Matin manually messaged or read this user's PV."""
        current = time.time() if now is None else now
        session = self.get_session(user_id)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO chat_sessions (
                    user_id, intro_sent_at, last_bot_reply_at, last_human_interaction_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_human_interaction_at = excluded.last_human_interaction_at
                """,
                (user_id, session.intro_sent_at, session.last_bot_reply_at, current),
            )

    def reset_contact(self, user_id: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM contact_profiles WHERE user_id = ?", (user_id,))
            self._conn.execute("DELETE FROM chat_sessions WHERE user_id = ?", (user_id,))

    # ------------------------------------------------------------------
    # Bot-sent message ID tracking (to separate AI replies from Matin)
    # ------------------------------------------------------------------

    def record_bot_message(
        self,
        chat_id: int,
        message_id: int,
        kind: str = "reply",
        now: float | None = None,
    ) -> None:
        current = time.time() if now is None else now
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO bot_sent_messages (chat_id, message_id, sent_at, kind)
                VALUES (?, ?, ?, ?)
                """,
                (chat_id, message_id, current, kind),
            )

    def is_bot_message(self, chat_id: int, message_id: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM bot_sent_messages WHERE chat_id = ? AND message_id = ?",
            (chat_id, message_id),
        ).fetchone()
        return row is not None

    def get_bot_message_ids_for_chat(self, chat_id: int, limit: int = 500) -> set[int]:
        rows = self._conn.execute(
            """
            SELECT message_id FROM bot_sent_messages
            WHERE chat_id = ?
            ORDER BY sent_at DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
        return {int(row["message_id"]) for row in rows}

    # ------------------------------------------------------------------
    # Key-value state
    # ------------------------------------------------------------------

    def get_state(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM app_state WHERE key = ?",
            (key,),
        ).fetchone()
        return str(row["value"]) if row is not None else default

    def set_state(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO app_state (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )
