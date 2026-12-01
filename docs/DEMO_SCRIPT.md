# RentSaathi Live Demo Script (2-Minute Flow)

> **Live-Data Rule Reminder:** RentSaathi ships with zero hardcoded vehicles, prices, or accounts. Enter all shop data through the dashboard UI before starting the demo.

---

## Pre-Demo Setup (5 Minutes Before)

### 1. Start Services
Open three terminals in the repository root:

- **Terminal 1 (Backend API):**
  ```powershell
  $env:PYTHONPATH="backend"
  .\backend\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
  ```
- **Terminal 2 (Telegram Bot Polling):**
  ```powershell
  $env:PYTHONPATH="backend"
  .\backend\.venv\Scripts\python.exe backend/scripts/run_bot.py
  ```
- **Terminal 3 (Next.js Dashboard):**
  ```powershell
  npm --prefix dashboard run dev
  ```
- Verify `/health` at `http://127.0.0.1:8000/health` returns `"status": "ok"`, `"uploads.ok": true`, and expected integration modes (`razorpay: "test"`, `llm: "live"`, `telegram: "live"`).

### 2. First-Run Owner Setup & Dashboard Entry
Open `http://localhost:3000/login`:
1. **Create Owner Account** (only shown while no owner exists).
2. Navigate to **`/settings`** and enter Shop Settings:
   - **Shop Name:** `Goa Scooters & Bikes`
   - **Advance Percent:** `20`
   - **Currency:** `INR`
   - **Rate Limit / Minute:** `10`
   - **Daily LLM Call Cap:** `500`
   - Click **Save Settings**.
3. Click **Link Telegram**, copy the 6-character code, and send `/link <code>` from the owner's Telegram account to the bot.
4. Click **Test LLM**, **Test Telegram**, and **Verify Keys** (confirm Razorpay reports `TEST mode`).
5. Navigate to **`/fleet`** and enter these 3 vehicles through the **Add Vehicle** modal:
   - `Honda Activa 6G` | type: `scooter` | price/day: `500`
   - `TVS Jupiter 125` | type: `scooter` | price/day: `550`
   - `Royal Enfield Classic 350` | type: `bike` | price/day: `1200`

### 3. Prepare Demo Photos (On Customer Phone)
Keep 2 sets of 5 photos ready on the customer phone (front, back, left, right, close-up):
- **Set A (Pickup):** clean two-wheeler photos.
- **Set B (Return):** same angles, with one visible scratch/mark on the front or side panel for damage detection.

---

## Exact 2-Minute Demo Flow

### 0:00 - 0:30 | Customer Books in Hinglish via Telegram
1. From the **customer phone** in Telegram, send `/start`, then send:
   `scooter chahiye 3 din ke liye`
2. Bot checks live SQLite fleet availability (`Honda Activa 6G @ ₹500/day`), creates a `quoted` booking (Total: ₹1,500, Advance: ₹300), and sends a Razorpay link clearly tagged `[TEST MODE - No real money will be charged]`.
3. Show `/bookings` on the dashboard updating with the new `quoted` booking and the amber **TEST MODE** banner at the top.

### 0:30 - 0:55 | Test Payment & Confirmation
1. Complete the Razorpay **Test Mode** payment on the link (using Razorpay test UPI/netbanking).
2. Signed webhook (`POST /webhooks/razorpay`) verifies signature, transitions `quoted -> advance_paid -> confirmed`, notifies the customer to send pickup photos, and alerts the owner on Telegram.

### 0:55 - 1:25 | Guided 5-Angle Pickup & Return Inspection
1. Customer sends **Pickup Photos 1–5** (`front` -> `back` -> `left` -> `right` -> `closeup`).
   - Bot prompts each next angle by name (`"Photo 2 of 5: back of the vehicle"`).
   - On Photo 5, booking moves to `picked_up` and owner gets a pickup alert.
2. Customer sends **Return Photos 1–5** (with visible mark on one angle).
   - On Photo 5, OpenCV (ORB + homography) highlights the changed region and Gemini Vision compares pickup vs return.
   - Booking moves `returned -> under_review`.

### 1:25 - 2:00 | Owner Review, PDF Invoice & Public Evidence Report
1. **Owner Telegram** receives the highlighted diff photo, AI description, confidence score, and **Confirm Damage / Dismiss** buttons.
2. Open **`/bookings/[id]`** on the dashboard:
   - Show the status timeline, side-by-side pickup vs return photos, and highlighted damage card.
   - Enter damage charge (e.g. `500`) and click **Confirm Damage** (or tap **Confirm Damage** + `/charge <report_id> 500` in Telegram).
3. Booking transitions to **`closed`**, PDF invoice (`reportlab`) is generated, and customer receives the settlement + public report link (`/report/[token]`).
4. Open **Download Invoice PDF** and the **`/report/[token]`** public page to show read-only customer evidence.

---

## Fallback Steps (If Anything Fails Live)

1. **Razorpay webhook cannot reach localhost (missing ngrok/tunnel):**
   - Run a signed webhook replay locally against `http://127.0.0.1:8000/webhooks/razorpay` using `RAZORPAY_WEBHOOK_SECRET` (or verify `simulate_rental_chat.py` step).
2. **Telegram polling delayed / hotel Wi-Fi blocks Telegram:**
   - Run the offline terminal chat (`python backend/scripts/chat_cli.py`) or `python backend/scripts/simulate_rental_chat.py` to demonstrate the full Hinglish booking, 5-angle flow, and DB state directly.
3. **LLM API rate limit or timeout during demo:**
   - RentSaathi catches the timeout/error, sends a friendly retry message to the customer, and logs an `llm_error` notification to the owner. Switch to `/bookings/[id]` to show pre-recorded inspection comparison results or re-submit after a brief wait.
4. **Blurry photo rejected on stage:**
   - Expected behaviour! Point out the automatic Laplacian blur / resolution rejection keeping the current angle unchanged, then send a crisp photo.
