"""Entrypoint for running Matin's Telegram Personal AI Assistant."""

from __future__ import annotations

import asyncio
import logging
import sys

from src.bot import TelegramPersonalAI
from src.config import Settings


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Keep noisy Telethon internal logs readable
    logging.getLogger("telethon").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def _amain() -> None:
    settings = Settings.from_env(require_telegram=True)
    _configure_logging(settings.log_level)

    bot = TelegramPersonalAI(settings)
    await bot.run_forever()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        asyncio.run(_amain())
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
