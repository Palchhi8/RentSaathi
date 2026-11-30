# RentSaathi: project spec

## What it is
Chat-based assistant for two-wheeler rental shops in Goa. A customer books and picks up a vehicle through chat; the same chat collects photos at pickup and return; an AI referee compares the photos and reports only NEW damage. The owner approves or dismisses findings from the chat app or the web dashboard.

## Stack
Backend: Python 3.11, FastAPI, SQLAlchemy 2, Pydantic, SQLite. Vision: [LLM] vision + OpenCV (ORB + homography). Agent: [LLM] with tool calling. Channels: Telegram (python-telegram-bot, polling) behind a channel adapter interface so WhatsApp can be added. Frontend: Next.js (App Router, TypeScript, Tailwind). Payments: Razorpay (test mode now, live keys later with no code change), signed webhook. Invoice: reportlab. Files: local uploads/ folder.

## Booking status flow (single source of truth)
inquiry -> quoted -> advance_paid -> confirmed -> picked_up -> returned -> under_review -> closed (cancelled allowed from inquiry, quoted, confirmed).

## Rules that always apply
1. Every status change goes through one function: move(booking, new_status). Nothing else sets booking.status.
2. Prices and availability come only from the database, never invented by the LLM.
3. Anything unusual (discount, complaint, damage finding) is escalated to the owner.
4. Customers have no accounts. Identity is the pair (channel, chat id). One owner account with login. Public report links use a long random token, never the booking id.
5. The vision result is never a final verdict: always store the raw model output, a confidence score and an owner decision.
6. Secrets only in .env, never committed.
7. Small focused changes, a test for each new behaviour, one line in BUILD_NOTES.md for every snag.

## Live-data rule
- No seed scripts, fixture data, demo data, or hardcoded vehicles, prices, names, chat ids or percentages in the running app. All data is created through the API, the dashboard, or chat.
- Mocks and fakes are allowed only inside automated tests, never in application code paths.
- Business configuration lives in a Settings table editable by the owner (shop name, advance percentage, currency, rate limits). Secrets live only in .env.
- Every list view needs an empty state.
- The owner account is created through a first-run setup that works only while no owner exists.
- The owner links their chat app with a one-time code, not an id in .env.

## Honesty rule for partially live features
- Any integration that is not fully live (Razorpay test mode, WhatsApp test number) must say so in the UI, in chat messages and in logs. Detect the mode from the credentials, never from a hardcoded flag.
- The Settings page shows each integration as Live, Test mode, or Not configured.

## Channel rule
All chat logic lives in services, never in a channel library. Channels implement one interface: send_text, send_photo, send_buttons, download_photo. Bookings and messages store channel and chat id.

## Scope
In: booking agent, Razorpay payments, guided 5-angle photo inspection (front, back, left, right, close-up), damage referee, owner approval, shareable report, PDF invoice, owner login, 6 web pages (login, bookings, booking detail, fleet and calendar, settings, public report).
Out: customer accounts, live money until KYC, multiple shops, other vehicle types, analytics, mobile app.
