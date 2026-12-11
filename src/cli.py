"""Diagnostics CLI to test the custom FastAPI DeepSeek server and intimacy analyzer.

Usage:
    python -m src.cli test-ai
    python -m src.cli test-ai --image path/to/photo.jpg
    python -m src.cli test-analyzer
"""

from __future__ import annotations

import argparse
import asyncio
import mimetypes
import sys
from pathlib import Path

from src.ai_client import DeepSeekFastAPIClient, ImageAttachment
from src.analyzer import HistoryEntry, RelationshipAnalyzer
from src.config import Settings
from src.storage import AssistantStorage


async def _cmd_test_ai(image_path: str | None) -> int:
    settings = Settings.from_env(require_telegram=False)
    client = DeepSeekFastAPIClient(settings)
    try:
        print(f"AI_API_MODE      : {settings.ai_api_mode}")
        print(f"AI_ENDPOINT_URL  : {settings.ai_endpoint_url}")
        print(f"IMAGE_FALLBACK   : {settings.ai_image_fallback_url or '(disabled)'}")
        print(f"IMAGE_TRANSPORT  : {settings.ai_image_transport}")
        print("-" * 60)

        schema = await client.inspect_openapi()
        if schema and isinstance(schema.get("paths"), dict):
            print("Discovered FastAPI routes from /openapi.json:")
            for path, methods in schema["paths"].items():
                if isinstance(methods, dict):
                    m_list = ", ".join(m.upper() for m in methods.keys())
                    print(f"  {m_list:12s} {path}")
            print("-" * 60)
        else:
            print("Note: /openapi.json was not readable (continuing with direct test).")

        print("1) Testing text completion...")
        reply = await client.chat(
            [{"role": "user", "content": "فقط کلمه «موفق» را برگردان."}],
            temperature=0.1,
        )
        print(f"   Response: {reply!r}")

        if image_path:
            path = Path(image_path)
            if not path.exists():
                print(f"Image file not found: {path}", file=sys.stderr)
                return 2
            mime, _ = mimetypes.guess_type(str(path))
            attachment = ImageAttachment(
                data=path.read_bytes(),
                mime_type=mime or "image/jpeg",
                filename=path.name,
            )
            print(f"2) Testing image analysis with {path.name} ({len(attachment.data)} bytes)...")
            img_reply = await client.chat(
                [{"role": "user", "content": "در یک جمله فارسی بگو داخل این عکس چه چیزی دیده می‌شود."}],
                images=[attachment],
                temperature=0.2,
            )
            print(f"   Image response: {img_reply!r}")

        print("SUCCESS: AI server test passed.")
        return 0
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        await client.close()


async def _cmd_test_analyzer() -> int:
    settings = Settings.from_env(require_telegram=False)
    storage = AssistantStorage(":memory:")
    client = DeepSeekFastAPIClient(settings)
    analyzer = RelationshipAnalyzer(settings, storage, client)

    sample_history = [
        HistoryEntry(sender_is_owner=False, text="سلام متین چطوری داداش؟"),
        HistoryEntry(sender_is_owner=True, text="به به آقا رضا! فدات شم مشتی تو چطوری؟"),
        HistoryEntry(sender_is_owner=False, text="شکر، امشب پایه گیم هستی یا باز درگیر کدی؟"),
        HistoryEntry(sender_is_owner=True, text="والا درگیر یه پروژه باحالم ولی ساعت ۱۱ میام دیسکورد 😂"),
        HistoryEntry(sender_is_owner=False, text="دمت گرم پس ۱۱ می‌بینمت"),
        HistoryEntry(sender_is_owner=True, text="حله داش"),
    ]
    try:
        profile = await analyzer.analyze_contact(
            user_id=999001,
            display_name="رضا",
            username="reza_sample",
            history=sample_history,
            force_refresh=True,
        )
        print("Analyzed Sample Contact Profile:")
        print(f"  intimacy_score     : {profile.intimacy_score}/5")
        print(f"  relationship_guess : {profile.relationship_guess}")
        print(f"  addressing_style   : {profile.addressing_style}")
        print(f"  vibe_notes         : {profile.vibe_notes}")
        print(f"  tone_instruction   : {profile.tone_instruction}")
        return 0
    finally:
        await client.close()
        storage.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Diagnostics CLI for telPersonalAI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ai = sub.add_parser("test-ai", help="Test text and optional image requests to FastAPI DeepSeek")
    p_ai.add_argument("--image", default=None, help="Optional path to a local image file to test vision")

    sub.add_parser("test-analyzer", help="Run the intimacy analyzer prompt on a sample Persian chat")

    args = parser.parse_args()
    if args.command == "test-ai":
        sys.exit(asyncio.run(_cmd_test_ai(args.image)))
    elif args.command == "test-analyzer":
        sys.exit(asyncio.run(_cmd_test_analyzer()))


if __name__ == "__main__":
    main()
