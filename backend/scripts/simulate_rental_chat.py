"""Simulated rental workflow runner demonstrating the complete customer chat flow.

Demonstrates:
1. /start command
2. Customer inquiry: "scooter chahiye 3 din ke liye"
3. Advance payment simulation -> moves to confirmed
4. 5-angle pickup inspection with photos (front, back, left, right, closeup) -> moves to picked_up
5. 5-angle return inspection with photos -> moves to returned -> under_review with DamageReport
"""
import asyncio
import datetime
import os
import sys

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import cv2
import numpy as np

from app.channels.base import InMemoryChannelAdapter
from app.db import SessionLocal, init_db
from app.models import Booking, Vehicle
from app.services.bookings import move
from app.services.conversation import handle_incoming


def make_sharp_photo(angle: str) -> bytes:
    """Create a high-contrast sharp photo representing vehicle angle."""
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    for i in range(0, 400, 40):
        cv2.line(img, (i, 0), (i, 400), (255, 255, 255), 2)
    cv2.putText(img, f"VEHICLE: {angle.upper()}", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    _, buf = cv2.imencode(".jpg", img)
    return bytes(buf)


async def main():
    print("=" * 65)
    print("      RentSaathi - Full End-to-End Chat Rental Simulation")
    print("=" * 65)

    init_db()
    db = SessionLocal()
    channel = "telegram"
    chat_id = "simulated_phone_user_007"
    adapter = InMemoryChannelAdapter()

    # Ensure at least one active vehicle exists
    v = db.query(Vehicle).filter(Vehicle.type == "scooter", Vehicle.active.is_(True)).first()
    if not v:
        v = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
        db.add(v)
        db.commit()

    print("\n--- Step 1: Customer sends /start ---")
    res = await handle_incoming(channel, chat_id, text="/start", adapter=adapter, db=db)
    print(f"Customer: /start")
    print(f"RentSaathi:\n{res['text']}\n")

    print("--- Step 2: Customer inquires about scooter rental ---")
    res = await handle_incoming(channel, chat_id, text="scooter chahiye 3 din ke liye", adapter=adapter, db=db)
    print(f"Customer: scooter chahiye 3 din ke liye")
    print(f"RentSaathi:\n{res['text']}\n")

    # Find the newly created quoted booking
    booking = (
        db.query(Booking)
        .filter(Booking.customer_channel == channel, Booking.customer_chat_id == chat_id)
        .order_by(Booking.id.desc())
        .first()
    )
    print(f"-> Booking #{booking.id} created in DB with status: '{booking.status}', Total: {booking.total_amount}")

    # Advance payment simulated
    print("\n--- Step 3: Advance Payment Received ---")
    move(booking, "advance_paid", db=db)
    move(booking, "confirmed", db=db)
    db.commit()
    print(f"-> Booking #{booking.id} status transitioned to: '{booking.status}' (ready for pickup inspection)")

    # Step 4: 5-angle pickup inspection
    print("\n--- Step 4: Pickup Inspection (5 Angles) ---")
    angles = ["front", "back", "left", "right", "closeup"]
    for i, angle in enumerate(angles, 1):
        photo = make_sharp_photo(angle)
        res = await handle_incoming(channel, chat_id, photo=photo, adapter=adapter, db=db)
        print(f"Customer uploaded Photo {i} ({angle})")
        print(f"RentSaathi: {res['text']}")

    db.refresh(booking)
    print(f"-> Booking #{booking.id} status after pickup: '{booking.status}'\n")

    # Step 5: 5-angle return inspection
    print("--- Step 5: Return Inspection (5 Angles) ---")
    for i, angle in enumerate(angles, 1):
        photo = make_sharp_photo(angle)
        res = await handle_incoming(channel, chat_id, photo=photo, adapter=adapter, db=db)
        print(f"Customer uploaded Return Photo {i} ({angle})")
        print(f"RentSaathi: {res['text']}")

    db.refresh(booking)
    print(f"\n-> Booking #{booking.id} status after return & comparison: '{booking.status}'")
    if booking.damage_report:
        print(f"-> Damage Report ID: {booking.damage_report.id}, Confidence: {booking.damage_report.confidence}, Decision: {booking.damage_report.owner_decision}")
        print(f"-> Report Token URL: /public/report/{booking.report_token}")

    print("\nSimulation complete! Rental lifecycle finished successfully.")
    db.close()


if __name__ == "__main__":
    asyncio.run(main())
