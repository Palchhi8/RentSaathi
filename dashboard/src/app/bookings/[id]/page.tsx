"use client";

import React, { Suspense, useCallback, useEffect, useState, use } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import DashboardShell from "@/components/DashboardShell";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Download,
  ExternalLink,
  Loader2,
  ShieldAlert,
  XCircle,
} from "lucide-react";

interface DamageFinding {
  angle: string;
  new_damage: boolean;
  description?: string;
  location?: string;
  confidence: number;
  photo_quality_ok?: boolean;
  highlight_rel_path?: string;
}

interface BookingDetail {
  id: number;
  vehicle_id: number;
  vehicle_name: string;
  vehicle_type: string;
  price_per_day: number;
  customer_name: string;
  customer_channel: string;
  customer_chat_id: string;
  start_date: string;
  end_date: string;
  total_amount: number;
  advance_amount: number;
  deposit_amount: number;
  deposit_held: number;
  deposit_resolution: string;
  deposit_deducted: number;
  deposit_refunded: number;
  customer_profile: {
    id: number;
    status: string;
    phone: string | null;
  } | null;
  status: string;
  report_token: string;
  created_at: string;
  pickup_photos: Record<string, string>;
  return_photos: Record<string, string>;
  damage_report: {
    id: number;
    confidence: number;
    owner_decision: string;
    damage_charge: number;
    findings: DamageFinding[];
    created_at: string;
  } | null;
}

const TIMELINE_STEPS = [
  "inquiry",
  "quoted",
  "advance_paid",
  "confirmed",
  "picked_up",
  "returned",
  "under_review",
  "closed",
];

const ANGLES = ["front", "back", "left", "right", "closeup"];

function BookingDetailContent({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const resolvedParams = use(params);
  const bookingId = resolvedParams.id;
  const router = useRouter();

  const [booking, setBooking] = useState<BookingDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [damageChargeInput, setDamageChargeInput] = useState("0");
  const [depositActionInput, setDepositActionInput] = useState<"refund" | "deduct">("refund");
  const [submittingDecision, setSubmittingDecision] = useState(false);
  const [decisionMessage, setDecisionMessage] = useState("");

  const loadBookingState = useCallback(async () => {
    try {
      const res = await fetch(`/api/backend/bookings/${bookingId}`);
      if (res.status === 401) {
        return { unauthorized: true as const };
      }
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.detail || "Booking not found");
      }
      const data: BookingDetail = await res.json();
      return { unauthorized: false as const, data };
    } catch (err) {
      return {
        unauthorized: false as const,
        error: err instanceof Error ? err.message : "Failed to load booking.",
      };
    }
  }, [bookingId]);

  const applyBookingResult = useCallback(
    (result: Awaited<ReturnType<typeof loadBookingState>>) => {
      if (result.unauthorized) {
        router.push("/login");
        return;
      }
      if ("error" in result && result.error) {
        setError(result.error);
      } else if ("data" in result && result.data) {
        setError("");
        setBooking(result.data);
        if (result.data.damage_report) {
          setDamageChargeInput(String(result.data.damage_report.damage_charge || 0));
          setDepositActionInput(
            (result.data.damage_report.damage_charge || 0) > 0 ? "deduct" : "refund"
          );
        }
      }
      setLoading(false);
    },
    [router]
  );

  const fetchBooking = useCallback(async () => {
    applyBookingResult(await loadBookingState());
  }, [applyBookingResult, loadBookingState]);

  useEffect(() => {
    let cancelled = false;
    void loadBookingState().then((result) => {
      if (!cancelled) applyBookingResult(result);
    });
    return () => {
      cancelled = true;
    };
  }, [loadBookingState, applyBookingResult]);

  const handleDecision = async (decision: "confirmed" | "dismissed") => {
    if (!booking?.damage_report) return;
    setSubmittingDecision(true);
    setDecisionMessage("");
    setError("");

    const chargeValue = decision === "confirmed" ? parseFloat(damageChargeInput) || 0 : 0;

    try {
      const res = await fetch(`/api/backend/reports/${booking.damage_report.id}/decision`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          damage_charge: chargeValue,
          deposit_action: booking.deposit_held > 0 ? depositActionInput : undefined,
        }),
      });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.detail || "Failed to save decision");
      }
      setDecisionMessage(
        `Decision "${decision}" saved successfully! Invoice generated and booking closed.`
      );
      await fetchBooking();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error submitting decision");
    } finally {
      setSubmittingDecision(false);
    }
  };

  const currentStepIndex = booking ? TIMELINE_STEPS.indexOf(booking.status) : -1;

  return (
    <DashboardShell>
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Link
              href="/bookings"
              className="p-2 rounded-lg bg-white border border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-slate-50"
            >
              <ArrowLeft className="w-4 h-4" />
            </Link>
            <div>
              <h1 className="text-2xl font-bold text-slate-900">
                Booking #{bookingId}
              </h1>
              {booking && (
                <p className="text-sm text-slate-500 flex items-center gap-2">
                  <span>
                    {booking.vehicle_name} • {booking.customer_name} ({booking.customer_channel})
                  </span>
                  {booking.customer_profile && (
                    <Link
                      href={`/customers?id=${booking.customer_profile.id}`}
                      className="text-xs font-semibold px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 hover:bg-indigo-50 hover:text-indigo-700"
                    >
                      Trust: {booking.customer_profile.status}
                    </Link>
                  )}
                </p>
              )}
            </div>
          </div>

          {booking && (
            <div className="flex flex-wrap items-center gap-3">
              <Link
                href={`/report/${booking.report_token}`}
                target="_blank"
                className="inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50"
              >
                <ExternalLink className="w-4 h-4" />
                Public Report Link
              </Link>
              <a
                href={`/api/backend/bookings/${booking.id}/invoice`}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-semibold text-white bg-indigo-600 rounded-lg hover:bg-indigo-700"
              >
                <Download className="w-4 h-4" />
                Download Invoice PDF
              </a>
            </div>
          )}
        </div>

        {loading && (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex flex-col items-center justify-center gap-3 text-slate-500">
            <Loader2 className="w-7 h-7 animate-spin text-indigo-600" />
            <p className="text-sm">Loading booking details...</p>
          </div>
        )}

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-xl p-4 flex items-center gap-3 text-red-700 text-sm">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {decisionMessage && (
          <div className="bg-emerald-50 border border-emerald-200 rounded-xl p-4 flex items-center gap-3 text-emerald-800 text-sm">
            <CheckCircle2 className="w-5 h-5 shrink-0" />
            <span>{decisionMessage}</span>
          </div>
        )}

        {!loading && booking && (
          <>
            {/* Status Timeline */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900 uppercase tracking-wider mb-4">
                Booking Status Timeline
              </h2>
              {booking.status === "cancelled" ? (
                <div className="p-3 bg-gray-100 rounded-lg text-gray-700 font-medium text-sm">
                  This booking was cancelled.
                </div>
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2">
                  {TIMELINE_STEPS.map((step, idx) => {
                    const isCompleted = idx <= currentStepIndex;
                    const isCurrent = idx === currentStepIndex;
                    return (
                      <div
                        key={step}
                        className={`p-2.5 rounded-lg border text-center text-xs font-medium capitalize transition-colors ${
                          isCurrent
                            ? "bg-indigo-600 text-white border-indigo-600 shadow-sm"
                            : isCompleted
                            ? "bg-indigo-50 text-indigo-800 border-indigo-200"
                            : "bg-slate-50 text-slate-400 border-slate-200"
                        }`}
                      >
                        {step.replace("_", " ")}
                      </div>
                    );
                  })}
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 mt-6 pt-5 border-t border-slate-100 text-sm">
                <div>
                  <span className="text-slate-500 block">Rental Dates</span>
                  <span className="font-semibold text-slate-900">
                    {booking.start_date} to {booking.end_date}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Total Rental Amount</span>
                  <span className="font-semibold text-slate-900">
                    ₹{booking.total_amount.toFixed(2)}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Advance Paid</span>
                  <span className="font-semibold text-slate-900">
                    ₹{booking.advance_amount.toFixed(2)}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Security Deposit</span>
                  <span className="font-semibold text-slate-900">
                    ₹{(booking.deposit_held || booking.deposit_amount || 0).toFixed(2)}
                  </span>
                  {booking.deposit_resolution !== "none" && (
                    <span className="block text-xs text-slate-500 capitalize">
                      {booking.deposit_resolution}
                      {booking.deposit_deducted > 0 ? ` (Deducted ₹${booking.deposit_deducted.toFixed(2)})` : ""}
                      {booking.deposit_refunded > 0 ? ` (Refund ₹${booking.deposit_refunded.toFixed(2)})` : ""}
                    </span>
                  )}
                </div>
              </div>
            </div>

            {/* Damage Report & Owner Approval Controls */}
            {booking.damage_report && (
              <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-5">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-100 pb-4">
                  <div>
                    <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                      <ShieldAlert className="w-5 h-5 text-indigo-600" />
                      AI Referee Damage Assessment
                    </h2>
                    <p className="text-sm text-slate-500">
                      Overall Confidence: <strong className="text-slate-900">{Math.round(booking.damage_report.confidence * 100)}%</strong> • Current Decision:{" "}
                      <span className="capitalize font-semibold text-indigo-700">
                        {booking.damage_report.owner_decision}
                      </span>
                    </p>
                  </div>

                  {/* Owner Confirm / Dismiss Form */}
                  <div className="flex flex-wrap items-center gap-3 bg-slate-50 p-3 rounded-lg border border-slate-200">
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Damage Charge (₹)
                      </label>
                      <input
                        type="number"
                        min="0"
                        step="50"
                        value={damageChargeInput}
                        onChange={(e) => setDamageChargeInput(e.target.value)}
                        className="w-28 px-2.5 py-1.5 border border-slate-300 rounded-md text-sm text-slate-900 bg-white"
                      />
                    </div>
                    {booking.deposit_held > 0 && (
                      <div>
                        <label className="block text-xs font-medium text-slate-600 mb-1">
                          Deposit Held (₹{booking.deposit_held.toFixed(0)})
                        </label>
                        <select
                          value={depositActionInput}
                          onChange={(e) =>
                            setDepositActionInput(e.target.value as "refund" | "deduct")
                          }
                          className="px-2.5 py-1.5 border border-slate-300 rounded-md text-sm text-slate-900 bg-white"
                        >
                          <option value="refund">Refund Deposit</option>
                          <option value="deduct">Deduct from Deposit</option>
                        </select>
                      </div>
                    )}
                    <button
                      onClick={() => handleDecision("confirmed")}
                      disabled={submittingDecision}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-sm font-semibold text-white bg-rose-600 hover:bg-rose-700 disabled:opacity-50 cursor-pointer mt-4 sm:mt-0"
                    >
                      <AlertCircle className="w-4 h-4" />
                      Confirm Damage
                    </button>
                    <button
                      onClick={() => handleDecision("dismissed")}
                      disabled={submittingDecision}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-100 disabled:opacity-50 cursor-pointer mt-4 sm:mt-0"
                    >
                      <XCircle className="w-4 h-4" />
                      Dismiss
                    </button>
                  </div>
                </div>

                {/* Highlighted Findings Cards */}
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {booking.damage_report.findings.map((f, idx) => (
                    <div
                      key={idx}
                      className={`border rounded-lg p-4 space-y-3 ${
                        f.new_damage
                          ? "border-rose-300 bg-rose-50/40"
                          : "border-slate-200 bg-slate-50/40"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-bold uppercase text-slate-900">
                          {f.angle}
                        </span>
                        <span
                          className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                            f.new_damage
                              ? "bg-rose-100 text-rose-800"
                              : "bg-emerald-100 text-emerald-800"
                          }`}
                        >
                          {f.new_damage ? "New Damage" : "No New Damage"} ({Math.round(f.confidence * 100)}%)
                        </span>
                      </div>
                      {f.description && (
                        <p className="text-xs text-slate-700">{f.description}</p>
                      )}
                      {f.highlight_rel_path && (
                        <div className="rounded-md overflow-hidden border border-slate-200 bg-black/5">
                          <img
                            src={`/api/backend/files/${f.highlight_rel_path}`}
                            alt={`Highlighted diff for ${f.angle}`}
                            className="w-full h-44 object-cover"
                          />
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Side-by-Side Pickup vs Return Photos */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-5">
              <h2 className="text-lg font-bold text-slate-900">
                Pickup & Return Inspection Photos (Side by Side)
              </h2>

              <div className="space-y-6">
                {ANGLES.map((angle) => {
                  const pickupPath = booking.pickup_photos[angle];
                  const returnPath = booking.return_photos[angle];
                  return (
                    <div
                      key={angle}
                      className="border border-slate-200 rounded-xl p-4 bg-slate-50/50"
                    >
                      <h3 className="text-sm font-bold uppercase text-slate-700 mb-3">
                        Angle: {angle}
                      </h3>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                          <span className="block text-xs font-semibold text-slate-500 mb-1.5">
                            Pickup Photo
                          </span>
                          {pickupPath ? (
                            <img
                              src={`/api/backend/files/${pickupPath}`}
                              alt={`Pickup ${angle}`}
                              className="w-full h-56 object-cover rounded-lg border border-slate-200 bg-white"
                            />
                          ) : (
                            <div className="w-full h-56 rounded-lg border border-dashed border-slate-300 flex items-center justify-center text-xs text-slate-400 bg-white">
                              No pickup photo uploaded
                            </div>
                          )}
                        </div>
                        <div>
                          <span className="block text-xs font-semibold text-slate-500 mb-1.5">
                            Return Photo
                          </span>
                          {returnPath ? (
                            <img
                              src={`/api/backend/files/${returnPath}`}
                              alt={`Return ${angle}`}
                              className="w-full h-56 object-cover rounded-lg border border-slate-200 bg-white"
                            />
                          ) : (
                            <div className="w-full h-56 rounded-lg border border-dashed border-slate-300 flex items-center justify-center text-xs text-slate-400 bg-white">
                              No return photo uploaded
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        )}
      </div>
    </DashboardShell>
  );
}

export default function BookingDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-slate-50 flex items-center justify-center">
          <Loader2 className="w-7 h-7 animate-spin text-indigo-600" />
        </div>
      }
    >
      <BookingDetailContent params={params} />
    </Suspense>
  );
}
