"""Telegram bot runner script for RentSaathi.

Starts long-polling for incoming customer and owner Telegram messages.
Usage:
    python backend/scripts/run_bot.py
"""
import logging
import sys
import os

# Add backend directory to sys.path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from app.channels.telegram import TelegramAdapter
from app.config import settings
from app.db import SessionLocal, init_db
from app.logging_config import configure_logging
from app.services.verification import purge_expired_verification_docs

configure_logging()
logger = logging.getLogger("rentsaathi_bot")


def main():
    print("=" * 60)
    print("       RentSaathi Telegram Bot Runner")
    print("=" * 60)

    # 1. Initialize SQLite database and models
    init_db()
    logger.info("Database initialized.")

    # Run startup verification file retention check cleanly
    try:
        db = SessionLocal()
        try:
            purge_expired_verification_docs(db)
        finally:
            db.close()
    except Exception as e:
        logger.warning("Startup retention purge skipped: %s", e)

    # 2. Check token
    if not settings.telegram_bot_token:
        print("\n[CONFIGURATION ERROR]")
        print("TELEGRAM_BOT_TOKEN is not set.")
        print("Please configure your Telegram bot token in .env or environment:")
        print("    TELEGRAM_BOT_TOKEN=123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ\n")
        print("To create a bot, talk to @BotFather on Telegram, create a new bot,")
        print("and copy the API token into your .env file.\n")
        sys.exit(1)

    logger.info("Starting Telegram bot polling with configured token...")
    adapter = TelegramAdapter()
    adapter.run_polling()


if __name__ == "__main__":
    main()
