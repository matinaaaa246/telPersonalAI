"""Configuration loader and safe prompt/knowledge helpers."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    return int(value.strip())


def _parse_float(value: str | None, default: float) -> float:
    if value is None or value.strip() == "":
        return default
    return float(value.strip())


def _parse_int_set(value: str | None) -> set[int]:
    if not value or not value.strip():
        return set()
    result: set[int] = set()
    for part in value.split(","):
        cleaned = part.strip()
        if cleaned:
            result.add(int(cleaned))
    return result


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def render_template(template: str, variables: dict[str, str]) -> str:
    """Single-pass safe placeholder substitution for `{KEY}` tokens.

    Unlike `str.format`, braces inside replacement values (or JSON examples inside
    the template itself) are never parsed or broken.
    """
    if not variables:
        return template
    pattern = re.compile("|".join(re.escape(f"{{{k}}}") for k in variables))
    return pattern.sub(lambda m: variables[m.group(0)[1:-1]], template)


@dataclass(slots=True)
class ProxyConfig:
    proxy_type: str = ""
    host: str = ""
    port: int = 0
    username: str = ""
    password: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.proxy_type and self.host and self.port)

    def to_telethon_proxy(self) -> tuple[Any, ...] | None:
        if not self.enabled:
            return None
        import socks  # type: ignore[import-untyped]

        mapping = {
            "socks5": socks.SOCKS5,
            "socks4": socks.SOCKS4,
            "http": socks.HTTP,
        }
        kind = mapping.get(self.proxy_type.lower())
        if kind is None:
            raise ValueError(
                f"Unsupported TELEGRAM_PROXY_TYPE={self.proxy_type!r}. "
                "Use socks5, socks4, or http."
            )
        if self.username or self.password:
            return (kind, self.host, self.port, True, self.username, self.password)
        return (kind, self.host, self.port)


@dataclass(slots=True)
class Settings:
    # Telegram
    telegram_api_id: int
    telegram_api_hash: str
    telegram_session_name: Path
    proxy: ProxyConfig = field(default_factory=ProxyConfig)

    # AI FastAPI Server
    ai_api_mode: str = "openai"  # openai | universal | deepseek
    ai_endpoint_url: str = "http://127.0.0.1:8000/api/personal/v1/chat/completions"
    ai_image_fallback_url: str = "http://127.0.0.1:8000/api/personal/ask"
    ai_image_transport: str = "openai_vision"  # openai_vision | multipart | json_base64
    ai_multipart_prompt_field: str = "prompt"
    ai_multipart_file_field: str = "file"
    ai_api_key: str = ""
    ai_model: str = "deepseek-chat"
    ai_timeout_seconds: float = 120.0
    ai_max_retries: int = 2

    # Assistant Identity & Idle Presence
    owner_name: str = "متین"
    owner_english_name: str = "Matin"
    bot_emoji_prefix: str = "⚡"
    idle_activation_minutes: float = 7.0
    start_active: bool = False
    message_debounce_seconds: float = 4.0
    intro_cooldown_hours: float = 12.0

    # Context & Analysis
    intimacy_history_limit: int = 100
    reply_context_messages: int = 18
    profile_cache_ttl_hours: float = 168.0
    max_image_size_mb: float = 10.0
    blocked_user_ids: set[int] = field(default_factory=set)

    # Paths & Logging
    knowledge_file: Path = field(default_factory=lambda: PROJECT_ROOT / "knowledge" / "about_matin.md")
    intimacy_prompt_file: Path = field(
        default_factory=lambda: PROJECT_ROOT / "prompts" / "intimacy_analyzer.txt"
    )
    reply_prompt_file: Path = field(
        default_factory=lambda: PROJECT_ROOT / "prompts" / "assistant_reply.txt"
    )
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "assistant.db")
    log_level: str = "INFO"

    @property
    def idle_activation_seconds(self) -> float:
        return self.idle_activation_minutes * 60.0

    @property
    def max_image_size_bytes(self) -> int:
        return int(self.max_image_size_mb * 1024 * 1024)

    def load_knowledge(self) -> str:
        """Read Matin's knowledge profile live from disk so edits take effect immediately."""
        if not self.knowledge_file.exists():
            return f"نام مالک اکانت: {self.owner_name} ({self.owner_english_name}). اطلاعات تکمیلی ثبت نشده است."
        text = self.knowledge_file.read_text(encoding="utf-8").strip()
        # Strip HTML comments from the template markdown
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()
        return text or f"نام مالک اکانت: {self.owner_name} ({self.owner_english_name})."

    def load_intimacy_prompt(self) -> str:
        return self.intimacy_prompt_file.read_text(encoding="utf-8")

    def load_reply_prompt(self) -> str:
        return self.reply_prompt_file.read_text(encoding="utf-8")

    def ensure_directories(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.telegram_session_name.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env_path: Path | None = None, *, require_telegram: bool = True) -> Settings:
        load_dotenv(dotenv_path=env_path or (PROJECT_ROOT / ".env"), override=False)

        raw_api_id = os.getenv("TELEGRAM_API_ID", "").strip()
        raw_api_hash = os.getenv("TELEGRAM_API_HASH", "").strip()

        if require_telegram:
            if not raw_api_id or not raw_api_id.isdigit():
                raise ValueError(
                    "TELEGRAM_API_ID is missing or invalid in .env. "
                    "Get it from https://my.telegram.org/apps."
                )
            if not raw_api_hash or raw_api_hash == "your_telegram_api_hash_here":
                raise ValueError(
                    "TELEGRAM_API_HASH is missing in .env. "
                    "Get it from https://my.telegram.org/apps."
                )
            api_id = int(raw_api_id)
        else:
            api_id = int(raw_api_id) if raw_api_id.isdigit() else 0

        proxy = ProxyConfig(
            proxy_type=os.getenv("TELEGRAM_PROXY_TYPE", "").strip(),
            host=os.getenv("TELEGRAM_PROXY_HOST", "").strip(),
            port=_parse_int(os.getenv("TELEGRAM_PROXY_PORT"), 0),
            username=os.getenv("TELEGRAM_PROXY_USERNAME", "").strip(),
            password=os.getenv("TELEGRAM_PROXY_PASSWORD", "").strip(),
        )

        api_mode = os.getenv("AI_API_MODE", "openai").strip().lower()
        if api_mode not in {"openai", "universal", "deepseek"}:
            raise ValueError(
                f"Unsupported AI_API_MODE={api_mode!r}. Use openai, universal, or deepseek."
            )

        image_transport = os.getenv("AI_IMAGE_TRANSPORT", "openai_vision").strip().lower()
        if image_transport not in {"openai_vision", "multipart", "json_base64"}:
            raise ValueError(
                f"Unsupported AI_IMAGE_TRANSPORT={image_transport!r}. "
                "Use openai_vision, multipart, or json_base64."
            )

        return cls(
            telegram_api_id=api_id,
            telegram_api_hash=raw_api_hash,
            telegram_session_name=_resolve_path(
                os.getenv("TELEGRAM_SESSION_NAME", "data/matin_userbot")
            ),
            proxy=proxy,
            ai_api_mode=api_mode,
            ai_endpoint_url=os.getenv(
                "AI_ENDPOINT_URL",
                "http://127.0.0.1:8000/api/personal/v1/chat/completions",
            ).strip(),
            ai_image_fallback_url=os.getenv(
                "AI_IMAGE_FALLBACK_URL",
                "http://127.0.0.1:8000/api/personal/ask",
            ).strip(),
            ai_image_transport=image_transport,
            ai_multipart_prompt_field=os.getenv("AI_MULTIPART_PROMPT_FIELD", "prompt").strip(),
            ai_multipart_file_field=os.getenv("AI_MULTIPART_FILE_FIELD", "file").strip(),
            ai_api_key=os.getenv("AI_API_KEY", "").strip(),
            ai_model=os.getenv("AI_MODEL", "deepseek-chat").strip(),
            ai_timeout_seconds=_parse_float(os.getenv("AI_TIMEOUT_SECONDS"), 120.0),
            ai_max_retries=_parse_int(os.getenv("AI_MAX_RETRIES"), 2),
            owner_name=os.getenv("OWNER_NAME", "متین").strip() or "متین",
            owner_english_name=os.getenv("OWNER_ENGLISH_NAME", "Matin").strip() or "Matin",
            bot_emoji_prefix=os.getenv("BOT_EMOJI_PREFIX", "⚡").strip() or "⚡",
            idle_activation_minutes=_parse_float(os.getenv("IDLE_ACTIVATION_MINUTES"), 7.0),
            start_active=_parse_bool(os.getenv("START_ACTIVE"), False),
            message_debounce_seconds=_parse_float(os.getenv("MESSAGE_DEBOUNCE_SECONDS"), 4.0),
            intro_cooldown_hours=_parse_float(os.getenv("INTRO_COOLDOWN_HOURS"), 12.0),
            intimacy_history_limit=_parse_int(os.getenv("INTIMACY_HISTORY_LIMIT"), 100),
            reply_context_messages=_parse_int(os.getenv("REPLY_CONTEXT_MESSAGES"), 18),
            profile_cache_ttl_hours=_parse_float(os.getenv("PROFILE_CACHE_TTL_HOURS"), 168.0),
            max_image_size_mb=_parse_float(os.getenv("MAX_IMAGE_SIZE_MB"), 10.0),
            blocked_user_ids=_parse_int_set(os.getenv("BLOCKED_USER_IDS")),
            knowledge_file=_resolve_path(os.getenv("KNOWLEDGE_FILE", "knowledge/about_matin.md")),
            db_path=_resolve_path(os.getenv("DB_PATH", "data/assistant.db")),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        )
