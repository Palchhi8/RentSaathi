"""Terminal chat interface for testing RentSaathi booking agent without any channel."""
import argparse
import os
import sys

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from app.agent.loop import run_turn
from app.db import SessionLocal, init_db
from app.models import Vehicle
from app.routers.settings import get_or_create_settings


def start_cli(channel: str = "cli", chat_id: str = "cli_user_1"):
    init_db()
    session = SessionLocal()
    settings = get_or_create_settings(session)
    vehicles_count = session.query(Vehicle).filter(Vehicle.active.is_(True)).count()
    session.close()

    print("=" * 65)
    print("RentSaathi Chat CLI (Testing Terminal)")
    print(f"Shop: {settings.shop_name} | Advance: {settings.advance_percent}%")
    print(f"Active Vehicles in Fleet: {vehicles_count}")
    if vehicles_count == 0:
        print("[NOTE] Fleet is empty. Add active vehicles via API/Dashboard to test availability.")
    print("Type 'exit' or 'quit' to end chat.")
    print("=" * 65 + "\n")

    while True:
        try:
            user_input = input("Customer: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("Exiting RentSaathi Chat CLI. Bye!")
                break

            reply = run_turn(channel=channel, chat_id=chat_id, user_text=user_input)
            print(f"\nRentSaathi: {reply}\n")
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RentSaathi Terminal Chat CLI")
    parser.add_argument("--channel", default="cli", help="Channel name")
    parser.add_argument("--chat-id", default="cli_user_1", help="Chat ID")
    parser.add_argument("--message", help="Single message mode")
    args = parser.parse_args()

    if args.message:
        init_db()
        reply = run_turn(channel=args.channel, chat_id=args.chat_id, user_text=args.message)
        print(f"RentSaathi: {reply}")
    else:
        start_cli(channel=args.channel, chat_id=args.chat_id)
