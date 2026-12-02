"""Deterministic HTML templates rendered from database values in English, Hindi, or Hinglish."""
import html
import re
from typing import Any, Dict, List, Optional


def escape_html(value: Any) -> str:
    """Safely escape user or database strings for Telegram HTML parse_mode."""
    if value is None:
        return ""
    return html.escape(str(value), quote=False)


def sanitize_to_html(text: str) -> str:
    """
    Strip residual Markdown formatting from freeform LLM text and escape stray HTML symbols
    while preserving allowed Telegram HTML emphasis tags (<b>...</b>, <i>...</i>, <code>...</code>).
    """
    if not text:
        return ""
    # Protect safe balanced Telegram tags with tokens before escaping raw text
    placeholders: List[str] = []

    def _stash(match: re.Match) -> str:
        placeholders.append(match.group(0))
        return f"\x00TAG{len(placeholders) - 1}\x00"

    cleaned = re.sub(r"</?(?:b|strong|i|em|code)>", _stash, text, flags=re.IGNORECASE)
    # Remove Markdown bold/italic/heading/backtick markers cleanly
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"(?<!\w)\*([^\*\n]+?)\*(?!\w)", r"\1", cleaned)
    cleaned = cleaned.replace("*", "").replace("`", "")
    cleaned = html.escape(cleaned, quote=False)

    for idx, tag in enumerate(placeholders):
        norm = tag.lower().replace("strong>", "b>").replace("em>", "i>")
        cleaned = cleaned.replace(f"\x00TAG{idx}\x00", norm)
    return cleaned.strip()


def strip_html_tags(text: str) -> str:
    """Plain-text fallback if a client cannot parse HTML."""
    return html.unescape(re.sub(r"<[^>]+>", "", text or ""))


def render_availability_html(lang: str, result: Dict[str, Any]) -> str:
    """Render check_availability database output in customer's language using HTML <b>."""
    s_date = escape_html(result.get("start_date", ""))
    e_date = escape_html(result.get("end_date", ""))
    days = int(result.get("days") or 1)
    v_type = escape_html(result.get("vehicle_type", "vehicle"))
    vehicles = result.get("vehicles") or []

    if vehicles:
        lines = []
        for v in vehicles:
            vname = escape_html(v.get("name", "Vehicle"))
            rate = float(v.get("price_per_day") or 0.0)
            total = float(v.get("total_price") or (rate * days))
            lines.append(f"• <b>{vname}</b>: ₹{rate:.0f}/day (Total for {days} days: <b>₹{total:.0f}</b>)")
        body = "\n".join(lines)
        if lang == "hindi":
            return (
                f"<b>{s_date}</b> से <b>{e_date}</b> ({days} दिन) के लिए उपलब्ध {v_type}:\n"
                f"{body}\n\n"
                "कृपया बताएं आप इनमें से कौन-सा वाहन बुक करना चाहते हैं और आपका पूरा नाम क्या है?"
            )
        if lang == "hinglish":
            return (
                f"<b>{s_date}</b> se <b>{e_date}</b> ({days} din) ke liye available {v_type}:\n"
                f"{body}\n\n"
                "Kripya batayein kaunsi vehicle book karni hai aur aapka naam kya hai?"
            )
        return (
            f"Available {v_type}(s) from <b>{s_date}</b> to <b>{e_date}</b> ({days} day(s)):\n"
            f"{body}\n\n"
            "Which vehicle would you like to book, and what is your name?"
        )

    # Unavailable: include nearest free dates or other available vehicle types
    nearest = result.get("nearest_free_dates") or []
    others = result.get("other_available_types") or []
    extra_parts: List[str] = []
    if nearest:
        dates_str = ", ".join(
            f"<b>{escape_html(n.get('start_date'))} to {escape_html(n.get('end_date'))}</b>"
            for n in nearest[:2]
        )
        if lang == "hindi":
            extra_parts.append(f"नज़दीकी उपलब्ध तारीखें: {dates_str}")
        elif lang == "hinglish":
            extra_parts.append(f"Nearest free dates: {dates_str}")
        else:
            extra_parts.append(f"Nearest available dates: {dates_str}")
    if others:
        types_str = ", ".join(escape_html(o.get("vehicle_type")) for o in others if o.get("vehicle_type"))
        if types_str:
            if lang == "hindi":
                extra_parts.append(f"इन तारीखों पर अन्य उपलब्ध वाहन प्रकार: <b>{types_str}</b>")
            elif lang == "hinglish":
                extra_parts.append(f"In dates par available doosre vehicle types: <b>{types_str}</b>")
            else:
                extra_parts.append(f"Other available vehicle types for these dates: <b>{types_str}</b>")

    extra = ("\n" + "\n".join(extra_parts)) if extra_parts else ""
    if lang == "hindi":
        return f"क्षमा करें, <b>{s_date}</b> से <b>{e_date}</b> के लिए कोई {v_type} उपलब्ध नहीं है।{extra}"
    if lang == "hinglish":
        return f"Maaf kijiye, <b>{s_date}</b> se <b>{e_date}</b> ke liye koi {v_type} available nahi hai.{extra}"
    return f"Sorry, no {v_type} is available from <b>{s_date}</b> to <b>{e_date}</b>.{extra}"


def render_quote_html(
    lang: str,
    vehicle_name: str,
    start_date: str,
    end_date: str,
    days: int,
    daily_rate: float,
    total: float,
    advance: float,
    deposit: float = 0.0,
    currency: str = "INR",
) -> str:
    """Render deterministic price quote in customer's language."""
    vname = escape_html(vehicle_name)
    s_d = escape_html(start_date)
    e_d = escape_html(end_date)
    cur = escape_html(currency)
    dep_line = f"\n• Refundable deposit: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""

    if lang == "hindi":
        dep_hi = f"\n• रिफंडेबल सिक्योरिटी डिपॉज़िट: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
        return (
            f"<b>किराया कोटेशन ({cur})</b>\n"
            f"• वाहन: <b>{vname}</b>\n"
            f"• तारीखें: <b>{s_d}</b> से <b>{e_d}</b> ({days} दिन)\n"
            f"• दैनिक दर: ₹{daily_rate:.2f}/दिन\n"
            f"• कुल किराया: <b>₹{total:.2f}</b>\n"
            f"• बुकिंग एडवांस: <b>₹{advance:.2f}</b>{dep_hi}"
        )
    if lang == "hinglish":
        dep_hl = f"\n• Refundable security deposit: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
        return (
            f"<b>Rental Quote ({cur})</b>\n"
            f"• Vehicle: <b>{vname}</b>\n"
            f"• Dates: <b>{s_d}</b> se <b>{e_d}</b> ({days} din)\n"
            f"• Daily rate: ₹{daily_rate:.2f}/day\n"
            f"• Total rent: <b>₹{total:.2f}</b>\n"
            f"• Advance payment: <b>₹{advance:.2f}</b>{dep_hl}"
        )
    return (
        f"<b>Rental Quote ({cur})</b>\n"
        f"• Vehicle: <b>{vname}</b>\n"
        f"• Dates: <b>{s_d}</b> to <b>{e_d}</b> ({days} day(s))\n"
        f"• Daily rate: ₹{daily_rate:.2f}/day\n"
        f"• Total rent: <b>₹{total:.2f}</b>\n"
        f"• Advance payment: <b>₹{advance:.2f}</b>{dep_line}"
    )


def render_booking_summary_html(
    lang: str,
    customer_name: str,
    vehicle_name: str,
    start_date: str,
    end_date: str,
    days: int,
    daily_rate: float,
    total: float,
    advance: float,
    deposit: float = 0.0,
    currency: str = "INR",
) -> str:
    """Render booking confirmation summary before create_booking runs (Confirm / Change buttons)."""
    cname = escape_html(customer_name)
    vname = escape_html(vehicle_name)
    s_d = escape_html(start_date)
    e_d = escape_html(end_date)
    cur = escape_html(currency)

    if lang == "hindi":
        dep_line = f"\n• सिक्योरिटी डिपॉज़िट: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
        return (
            f"<b>बुकिंग सारांश — कृपया पुष्टि करें</b>\n"
            f"• नाम: <b>{cname}</b>\n"
            f"• वाहन: <b>{vname}</b>\n"
            f"• तारीखें: <b>{s_d}</b> से <b>{e_d}</b> ({days} दिन)\n"
            f"• दैनिक दर: ₹{daily_rate:.2f}/दिन\n"
            f"• कुल किराया: <b>₹{total:.2f}</b> ({cur})\n"
            f"• एडवांस भुगतान: <b>₹{advance:.2f}</b>{dep_line}\n\n"
            "बुकिंग बनाने के लिए नीचे <b>Confirm</b> दबाएं या बदलाव के लिए <b>Change</b> चुनें।"
        )
    if lang == "hinglish":
        dep_line = f"\n• Security deposit: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
        return (
            f"<b>Booking Summary — Kripya Confirm Karein</b>\n"
            f"• Naam: <b>{cname}</b>\n"
            f"• Vehicle: <b>{vname}</b>\n"
            f"• Dates: <b>{s_d}</b> se <b>{e_d}</b> ({days} din)\n"
            f"• Daily rate: ₹{daily_rate:.2f}/day\n"
            f"• Total rent: <b>₹{total:.2f}</b> ({cur})\n"
            f"• Advance payment: <b>₹{advance:.2f}</b>{dep_line}\n\n"
            "Booking create karne ke liye <b>Confirm</b> dabayein ya badalne ke liye <b>Change</b> chunein."
        )
    dep_line = f"\n• Security deposit: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
    return (
        f"<b>Booking Summary — Please Confirm</b>\n"
        f"• Name: <b>{cname}</b>\n"
        f"• Vehicle: <b>{vname}</b>\n"
        f"• Dates: <b>{s_d}</b> to <b>{e_d}</b> ({days} day(s))\n"
        f"• Daily rate: ₹{daily_rate:.2f}/day\n"
        f"• Total rent: <b>₹{total:.2f}</b> ({cur})\n"
        f"• Advance payment: <b>₹{advance:.2f}</b>{dep_line}\n\n"
        "Press <b>Confirm</b> below to create this booking, or <b>Change</b> to edit details."
    )


def render_payment_link_html(
    lang: str,
    booking_id: int,
    advance: float,
    deposit: float,
    total_due_now: float,
    payment_url: str,
    is_test_mode: bool = False,
) -> str:
    """Render deterministic Razorpay payment link message in HTML."""
    url_safe = escape_html(payment_url)
    if lang == "hindi":
        test_note = "<b>[TEST MODE - कोई वास्तविक राशि नहीं काटी जाएगी]</b>\n" if is_test_mode else ""
        dep = f"\n• रिफंडेबल सिक्योरिटी डिपॉज़िट: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
        return (
            f"{test_note}<b>बुकिंग #{booking_id}</b> की पुष्टि के लिए कृपया भुगतान पूरा करें:\n"
            f"• एडवांस भुगतान: <b>₹{advance:.2f}</b>{dep}\n"
            f"• अभी देय कुल राशि: <b>₹{total_due_now:.2f}</b>\n"
            f"{url_safe}"
        )
    if lang == "hinglish":
        test_note = "<b>[TEST MODE - Koi real paisa nahi katega]</b>\n" if is_test_mode else ""
        dep = f"\n• Refundable security deposit: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
        return (
            f"{test_note}<b>Booking #{booking_id}</b> confirm karne ke liye kripya payment complete karein:\n"
            f"• Advance payment: <b>₹{advance:.2f}</b>{dep}\n"
            f"• Abhi pay karne ke liye total: <b>₹{total_due_now:.2f}</b>\n"
            f"{url_safe}"
        )
    test_note = "<b>[TEST MODE - No real money will be charged]</b>\n" if is_test_mode else ""
    dep = f"\n• Refundable security deposit: <b>₹{deposit:.2f}</b>" if deposit > 0 else ""
    return (
        f"{test_note}Please complete payment to proceed with <b>Booking #{booking_id}</b>:\n"
        f"• Advance payment: <b>₹{advance:.2f}</b>{dep}\n"
        f"• Total due now: <b>₹{total_due_now:.2f}</b>\n"
        f"{url_safe}"
    )


def render_verification_prompt_html(
    lang: str,
    step: str,
    selfie_code: Optional[str] = None,
    terms_text: str = "",
    prefix: str = "",
) -> str:
    """Render verification instructions cleanly in English, Hindi, or Hinglish using HTML <b>."""
    pref_safe = escape_html(prefix)
    code_safe = escape_html(selfie_code or "")
    terms_safe = escape_html(terms_text.strip() or "Please confirm that you accept our rental terms and vehicle care responsibilities.")

    if step == "awaiting_phone":
        if lang == "hindi":
            return f"{pref_safe}बुकिंग कन्फ़र्म करने से पहले कृपया नीचे दिए गए <b>Share Phone Number</b> बटन से अपना फ़ोन नंबर साझा करें।"
        if lang == "hinglish":
            return f"{pref_safe}Booking confirm karne se pehle kripya neeche diye gaye <b>Share Phone Number</b> button se apna phone number share karein."
        return f"{pref_safe}Before we confirm your booking, please share your phone number using the <b>Share Phone Number</b> button below."

    if step == "awaiting_front":
        if lang == "hindi":
            return f"{pref_safe}धन्यवाद! अब कृपया अपने ड्राइविंग लाइसेंस के <b>FRONT</b> हिस्से की स्पष्ट फ़ोटो भेजें (सभी चारों कोने दिखने चाहिए)।"
        if lang == "hinglish":
            return f"{pref_safe}Shukriya! Ab kripya apne driving licence ke <b>FRONT</b> side ki clear photo bhejein (card ke chaaro corners visible hone chahiye)."
        return f"{pref_safe}Thank you! Now please send a clear photo of the <b>FRONT</b> side of your driving licence (ensure all 4 corners are visible without glare or blur)."

    if step == "awaiting_back":
        if lang == "hindi":
            return f"{pref_safe}लाइसेंस का फ्रंट सत्यापित हो गया! अब कृपया अपने ड्राइविंग लाइसेंस के <b>BACK</b> हिस्से की स्पष्ट फ़ोटो भेजें।"
        if lang == "hinglish":
            return f"{pref_safe}Licence front check ho gaya! Ab kripya apne driving licence ke <b>BACK</b> side ki clear photo bhejein."
        return f"{pref_safe}Front of driving licence checked! Now please send a clear photo of the <b>BACK</b> side of your driving licence."

    if step == "awaiting_selfie":
        if lang == "hindi":
            return (
                f"{pref_safe}बढ़िया! अब एक सेल्फ़ी भेजें जिसमें आपका चेहरा, आपका ड्राइविंग लाइसेंस कार्ड, "
                f"और कागज़ पर साफ़ लिखा यह कोड दिखाई दे: <b>{code_safe}</b>"
            )
        if lang == "hinglish":
            return (
                f"{pref_safe}Badhiya! Ab ek selfie bhejein jisme aapka face, driving licence card, "
                f"aur ek paper par likha yeh code visible ho: <b>{code_safe}</b>"
            )
        return (
            f"{pref_safe}Great! Now please send a selfie holding your driving licence AND a piece of paper "
            f"clearly showing this code: <b>{code_safe}</b>"
        )

    if step == "awaiting_terms":
        if lang == "hindi":
            return f"{pref_safe}आगे बढ़ने के लिए कृपया हमारी किराया शर्तें स्वीकार करें:\n\n{terms_safe}"
        if lang == "hinglish":
            return f"{pref_safe}Aage badhne ke liye kripya humare Rental Terms accept karein:\n\n{terms_safe}"
        return f"{pref_safe}Please review and accept our Rental Terms to proceed:\n\n{terms_safe}"

    return f"{pref_safe}✅ Verification steps submitted!"
