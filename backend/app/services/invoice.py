"""Invoice generation service using reportlab.

Per PROJECT_SPEC.md:
"services/invoice.py producing a PDF with reportlab: booking details, rental amount,
advance paid, approved damage charge, total due."
"""
import datetime
import logging
import os
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from app.logging_config import booking_log_context
from app.models import Booking, Setting, Vehicle
from app.routers.settings import get_or_create_settings

logger = logging.getLogger(__name__)
UPLOAD_ROOT = os.path.abspath("uploads")


def calculate_invoice_totals(booking: Booking) -> dict:
    """Calculate rental, advance, damage, deposit, and final balance due for a booking."""
    rental_amount = float(booking.total_amount)
    advance_paid = float(booking.advance_amount)

    damage_charge = 0.0
    owner_decision = "N/A"
    if booking.damage_report:
        owner_decision = booking.damage_report.owner_decision or "pending"
        damage_charge = float(booking.damage_report.damage_charge or 0.0)

    deposit_amount = float(getattr(booking, "deposit_amount", 0.0) or 0.0)
    deposit_held = float(getattr(booking, "deposit_held", 0.0) or 0.0)
    deposit_resolution = getattr(booking, "deposit_resolution", "none") or "none"
    deposit_deducted = float(getattr(booking, "deposit_deducted", 0.0) or 0.0)
    deposit_refunded = float(getattr(booking, "deposit_refunded", 0.0) or 0.0)

    total_due = max(0.0, round((rental_amount - advance_paid) + damage_charge - deposit_deducted, 2))

    return {
        "rental_amount": rental_amount,
        "advance_paid": advance_paid,
        "damage_charge": damage_charge,
        "owner_decision": owner_decision,
        "deposit_amount": deposit_amount,
        "deposit_held": deposit_held,
        "deposit_resolution": deposit_resolution,
        "deposit_deducted": deposit_deducted,
        "deposit_refunded": deposit_refunded,
        "total_due": total_due,
    }


def generate_invoice_pdf(
    booking: Booking,
    db: Session,
    out_path: Optional[str] = None,
) -> str:
    """
    Generate a professional PDF invoice for a booking using reportlab.
    Calculates rental amount, advance paid, approved damage charge, security deposit, and total due.
    Saves to uploads/{booking.id}/invoice.pdf and returns the file path.
    """
    if out_path:
        dest_path = os.path.abspath(out_path)
    else:
        dest_dir = os.path.join(UPLOAD_ROOT, str(booking.id))
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = os.path.join(dest_dir, "invoice.pdf")

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    shop_settings = get_or_create_settings(db)
    shop_name = shop_settings.shop_name or "RentSaathi Goa"
    currency = shop_settings.currency or "INR"

    # Fetch vehicle
    vehicle = db.query(Vehicle).filter(Vehicle.id == booking.vehicle_id).first()
    vehicle_name = vehicle.name if vehicle else "Two-Wheeler Rental"
    daily_rate = vehicle.price_per_day if vehicle else 0.0

    # Calculate financial numbers
    days = max(1, (booking.end_date - booking.start_date).days)
    totals = calculate_invoice_totals(booking)
    rental_amount = totals["rental_amount"]
    advance_paid = totals["advance_paid"]
    damage_charge = totals["damage_charge"]
    owner_decision = totals["owner_decision"]
    deposit_held = totals["deposit_held"]
    deposit_resolution = totals["deposit_resolution"]
    deposit_deducted = totals["deposit_deducted"]
    deposit_refunded = totals["deposit_refunded"]
    total_due = totals["total_due"]

    # Build PDF with ReportLab
    doc = SimpleDocTemplate(
        dest_path,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "InvoiceTitle",
        parent=styles["Heading1"],
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#1e293b"),
    )
    subtitle_style = ParagraphStyle(
        "InvoiceSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#64748b"),
    )
    header_style = ParagraphStyle(
        "InvoiceHeader",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0f172a"),
    )
    body_style = ParagraphStyle(
        "InvoiceBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
    )
    bold_body = ParagraphStyle(
        "InvoiceBold",
        parent=body_style,
        fontName="Helvetica-Bold",
    )

    story = []

    # 1. Header & Shop Info
    story.append(Paragraph(f"<b>{shop_name}</b>", title_style))
    story.append(Paragraph("Vehicle Rental Invoice & Return Settlement", subtitle_style))
    story.append(Spacer(1, 15))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")))
    story.append(Spacer(1, 15))

    # 2. Metadata Table
    meta_data = [
        [
            Paragraph(f"<b>Invoice #:</b> INV-{booking.id:05d}", body_style),
            Paragraph(f"<b>Date:</b> {datetime.date.today().isoformat()}", body_style),
        ],
        [
            Paragraph(f"<b>Customer Name:</b> {booking.customer_name}", body_style),
            Paragraph(f"<b>Booking Status:</b> {booking.status.upper()}", body_style),
        ],
        [
            Paragraph(f"<b>Vehicle:</b> {vehicle_name}", body_style),
            Paragraph(f"<b>Rental Duration:</b> {booking.start_date} to {booking.end_date} ({days} days)", body_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[260, 260])
    meta_table.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(meta_table)
    story.append(Spacer(1, 20))

    # 3. Itemized Financial Table
    story.append(Paragraph("<b>Itemized Charges & Payments</b>", header_style))
    story.append(Spacer(1, 8))

    item_rows = [
        [
            Paragraph("<b>Description</b>", bold_body),
            Paragraph("<b>Rate / Calculation</b>", bold_body),
            Paragraph(f"<b>Amount ({currency})</b>", bold_body),
        ],
        [
            Paragraph(f"Vehicle Rental ({vehicle_name})", body_style),
            Paragraph(f"{days} day(s) @ ₹{daily_rate:.2f}/day", body_style),
            Paragraph(f"₹{rental_amount:.2f}", body_style),
        ],
        [
            Paragraph("Advance Payment Received (Razorpay)", body_style),
            Paragraph("Paid at booking confirmation", body_style),
            Paragraph(f"-₹{advance_paid:.2f}", body_style),
        ],
    ]

    # Damage charge row if applicable
    if damage_charge > 0 or owner_decision != "N/A":
        dec_desc = f"Owner Decision: {owner_decision.capitalize()}"
        item_rows.append([
            Paragraph("Approved Return Damage Charge", body_style),
            Paragraph(dec_desc, body_style),
            Paragraph(f"₹{damage_charge:.2f}", body_style),
        ])

    # Security deposit rows if held
    if deposit_held > 0:
        item_rows.append([
            Paragraph("Security Deposit Held", body_style),
            Paragraph(f"Resolution: {deposit_resolution.capitalize()}", body_style),
            Paragraph(f"₹{deposit_held:.2f}", body_style),
        ])
        if deposit_resolution == "deducted" and deposit_deducted > 0:
            item_rows.append([
                Paragraph("Security Deposit Deducted", body_style),
                Paragraph("Applied toward damage/charges", body_style),
                Paragraph(f"-₹{deposit_deducted:.2f}", body_style),
            ])
        if deposit_refunded > 0:
            item_rows.append([
                Paragraph("Security Deposit Refundable / Refunded", body_style),
                Paragraph("Returned to customer", body_style),
                Paragraph(f"₹{deposit_refunded:.2f}", body_style),
            ])

    # Total Due row
    item_rows.append([
        Paragraph("<b>TOTAL BALANCE DUE:</b>", bold_body),
        Paragraph("", body_style),
        Paragraph(f"<b>₹{total_due:.2f}</b>", bold_body),
    ])

    item_table = Table(item_rows, colWidths=[240, 160, 120])
    item_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ("LINEBELOW", (0, 0), (-1, 0), 1.5, colors.HexColor("#94a3b8")),
            ("LINEBELOW", (0, 1), (-1, -2), 0.5, colors.HexColor("#e2e8f0")),
            ("LINEABOVE", (0, -1), (-1, -1), 1.5, colors.HexColor("#0f172a")),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#f8fafc")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("ALIGN", (2, 0), (2, -1), "RIGHT"),
        ])
    )
    story.append(item_table)
    story.append(Spacer(1, 30))

    # 4. Footer Note
    footer_text = (
        "Thank you for choosing RentSaathi! We hope you had a wonderful journey exploring Goa. "
        "For any inquiries regarding this settlement, please contact the shop owner."
    )
    story.append(Paragraph(footer_text, subtitle_style))

    with booking_log_context(booking.id):
        doc.build(story)
        logger.info("Generated PDF invoice at %s", dest_path)
    return dest_path
