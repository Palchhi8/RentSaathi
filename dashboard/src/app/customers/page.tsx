"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import DashboardShell from "@/components/DashboardShell";
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Flag,
  Loader2,
  Phone,
  ShieldCheck,
  UserCheck,
  Users,
  XCircle,
} from "lucide-react";

interface CheckItem {
  step?: string;
  check: string;
  status: "pass" | "warn" | "fail";
  reason: string;
}

interface CustomerSummary {
  id: number;
  channel: string;
  chat_id: string;
  phone: string | null;
  full_name: string | null;
  has_licence_hash: boolean;
  licence_last4: string | null;
  licence_masked: string | null;
  licence_expiry: string | null;
  dob: string | null;
  issue_state: string | null;
  vehicle_classes: string[];
  selfie_code: string | null;
  step_attempts: number;
  status:
    | "owner_approved"
    | "screened_pending_review"
    | "flagged"
    | "needs_review"
    | "blocked";
  flags: string[];
  checks: CheckItem[];
  notes: string;
  verification_step: string | null;
  terms_accepted_at: string | null;
  bookings_count: number;
  disputes_count: number;
  docs_count: number;
  updated_at: string;
}

interface VerificationDocItem {
  id: number;
  kind: "front" | "back" | "selfie" | string;
  image_phash?: string | null;
  extracted: Record<string, unknown>;
  file_available: boolean;
  retention_deleted_at: string | null;
  created_at: string;
}

interface CustomerDetail extends CustomerSummary {
  terms_accepted_text: string;
  docs: VerificationDocItem[];
  bookings: Array<{
    id: number;
    vehicle_name: string;
    start_date: string;
    end_date: string;
    total_amount: number;
    deposit_held: number;
    deposit_resolution: string;
    status: string;
  }>;
  disputes: Array<{
    report_id: number;
    booking_id: number;
    confidence: number;
    owner_decision: string;
    damage_charge: number;
  }>;
}

const TRUST_BADGE_MAP: Record<string, string> = {
  owner_approved: "bg-emerald-100 text-emerald-800 border-emerald-200",
  screened_pending_review: "bg-blue-100 text-blue-800 border-blue-200",
  flagged: "bg-amber-100 text-amber-800 border-amber-200",
  needs_review: "bg-orange-100 text-orange-800 border-orange-200",
  blocked: "bg-rose-100 text-rose-800 border-rose-200",
};

const CHECK_BADGE_MAP: Record<string, string> = {
  pass: "bg-emerald-50 text-emerald-800 border-emerald-200",
  warn: "bg-amber-50 text-amber-900 border-amber-200",
  fail: "bg-rose-50 text-rose-800 border-rose-200",
};

export default function CustomersPage() {
  const router = useRouter();
  const [customers, setCustomers] = useState<CustomerSummary[]>([]);
  const [selected, setSelected] = useState<CustomerDetail | null>(null);
  const [notesInput, setNotesInput] = useState("");
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [updatingStatus, setUpdatingStatus] = useState(false);
  const [error, setError] = useState("");

  const fetchCustomerDetail = useCallback(
    async (profileId: number) => {
      setDetailLoading(true);
      try {
        const res = await fetch(`/api/backend/customers/${profileId}`);
        if (res.status === 401) {
          router.push("/login");
          return;
        }
        if (!res.ok) throw new Error("Failed to load customer details");
        const detail: CustomerDetail = await res.json();
        setSelected(detail);
        setNotesInput(detail.notes || "");
      } catch (err) {
        setError(err instanceof Error ? err.message : "Error loading customer detail");
      } finally {
        setDetailLoading(false);
      }
    },
    [router]
  );

  const loadList = useCallback(async () => {
    try {
      const res = await fetch("/api/backend/customers");
      if (res.status === 401) {
        return { unauthorized: true as const };
      }
      if (!res.ok) throw new Error("Failed to load customers");
      const list: CustomerSummary[] = await res.json();
      return { unauthorized: false as const, list };
    } catch (err) {
      return {
        unauthorized: false as const,
        error: err instanceof Error ? err.message : "Error loading customers",
      };
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    void loadList().then((result) => {
      if (cancelled) return;
      if (result.unauthorized) {
        router.push("/login");
        return;
      }
      if ("error" in result && result.error) {
        setError(result.error);
      } else if ("list" in result && result.list) {
        const list = result.list;
        setError("");
        setCustomers(list);
        if (list.length > 0) {
          const urlId =
            typeof window !== "undefined"
              ? Number(new URLSearchParams(window.location.search).get("id") || 0)
              : 0;
          const targetId = list.find((c) => c.id === urlId)?.id ?? list[0].id;
          void fetchCustomerDetail(targetId);
        }
      }
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [loadList, router, fetchCustomerDetail]);

  const handleStatusAction = async (action: "approve" | "flag" | "block") => {
    if (!selected) return;
    setUpdatingStatus(true);
    setError("");
    try {
      const res = await fetch(`/api/backend/customers/${selected.id}/status`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, notes: notesInput }),
      });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.detail || "Failed to update customer status");
      }
      const listResult = await loadList();
      if (!listResult.unauthorized && "list" in listResult && listResult.list) {
        setCustomers(listResult.list);
      }
      await fetchCustomerDetail(selected.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error updating customer");
    } finally {
      setUpdatingStatus(false);
    }
  };

  return (
    <DashboardShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2">
            <ShieldCheck className="w-6 h-6 text-indigo-600" />
            Customer Verification & Trust
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Review driving licence front, back, selfie, automated screening checks, and approve customers.
          </p>
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 p-4 rounded-xl text-sm">
            {error}
          </div>
        )}

        {loading ? (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex items-center justify-center gap-2 text-slate-500">
            <Loader2 className="w-5 h-5 animate-spin text-indigo-600" />
            <span>Loading customer profiles...</span>
          </div>
        ) : customers.length === 0 ? (
          <div className="bg-white border border-slate-200 rounded-xl p-12 text-center">
            <Users className="w-10 h-10 text-slate-300 mx-auto mb-3" />
            <h3 className="text-base font-semibold text-slate-900">
              No customer verification profiles yet
            </h3>
            <p className="text-sm text-slate-500 mt-1">
              Customer profiles appear here automatically when customers book or complete verification via chat.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Customer List */}
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden shadow-sm divide-y divide-slate-100">
              {customers.map((c) => {
                const isSelected = selected?.id === c.id;
                return (
                  <button
                    key={c.id}
                    onClick={() => void fetchCustomerDetail(c.id)}
                    className={`w-full text-left p-4 transition-colors cursor-pointer ${
                      isSelected ? "bg-indigo-50/70" : "hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-900 truncate">
                        {c.full_name || `Chat ${c.chat_id}`}
                      </span>
                      <span
                        className={`px-2 py-0.5 text-xs font-semibold rounded-full border capitalize ${
                          TRUST_BADGE_MAP[c.status] || "bg-slate-100 text-slate-700"
                        }`}
                      >
                        {c.status.replaceAll("_", " ")}
                      </span>
                    </div>
                    <div className="text-xs text-slate-500 mt-1 flex items-center justify-between">
                      <span>{c.phone || `${c.channel}:${c.chat_id}`}</span>
                      <span>
                        {c.bookings_count} booking{c.bookings_count === 1 ? "" : "s"}
                      </span>
                    </div>
                    {c.flags.length > 0 && (
                      <div className="flex flex-wrap gap-1 mt-2">
                        {c.flags.map((f) => (
                          <span
                            key={f}
                            className="text-[11px] font-medium px-2 py-0.5 rounded bg-amber-100 text-amber-900"
                          >
                            {f}
                          </span>
                        ))}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>

            {/* Selected Customer Detail */}
            <div className="lg:col-span-2 space-y-6">
              {detailLoading || !selected ? (
                <div className="bg-white border border-slate-200 rounded-xl p-12 flex items-center justify-center text-slate-500">
                  <Loader2 className="w-5 h-5 animate-spin text-indigo-600 mr-2" />
                  Loading profile...
                </div>
              ) : (
                <>
                  {/* Profile Header & Actions */}
                  <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div>
                        <div className="flex items-center gap-2.5 flex-wrap">
                          <h2 className="text-xl font-bold text-slate-900">
                            {selected.full_name || `Customer (${selected.chat_id})`}
                          </h2>
                          <span
                            className={`px-2.5 py-0.5 text-xs font-semibold rounded-full border capitalize ${
                              TRUST_BADGE_MAP[selected.status] || "bg-slate-100 text-slate-700"
                            }`}
                          >
                            {selected.status.replaceAll("_", " ")}
                          </span>
                        </div>
                        <div className="text-sm text-slate-600 mt-1 flex flex-wrap gap-4">
                          <span className="inline-flex items-center gap-1">
                            <Phone className="w-3.5 h-3.5" />
                            {selected.phone || "Phone not shared yet"}
                          </span>
                          <span>
                            {selected.channel}:{selected.chat_id}
                          </span>
                          {selected.licence_masked && (
                            <span>Licence: {selected.licence_masked}</span>
                          )}
                          {selected.dob && <span>DOB: {selected.dob}</span>}
                          {selected.licence_expiry && (
                            <span>Expiry: {selected.licence_expiry}</span>
                          )}
                          {selected.issue_state && (
                            <span>State: {selected.issue_state}</span>
                          )}
                        </div>
                        {selected.vehicle_classes.length > 0 && (
                          <div className="text-xs text-slate-600 mt-1.5">
                            <strong>Vehicle Classes:</strong>{" "}
                            {selected.vehicle_classes.join(", ")}
                          </div>
                        )}
                      </div>

                      <div className="flex flex-wrap gap-2">
                        <button
                          onClick={() => void handleStatusAction("approve")}
                          disabled={updatingStatus}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-semibold text-white bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 cursor-pointer"
                        >
                          <UserCheck className="w-4 h-4" />
                          Approve
                        </button>
                        <button
                          onClick={() => void handleStatusAction("flag")}
                          disabled={updatingStatus}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-semibold text-amber-900 bg-amber-100 hover:bg-amber-200 disabled:opacity-50 cursor-pointer"
                        >
                          <Flag className="w-4 h-4" />
                          Flag
                        </button>
                        <button
                          onClick={() => void handleStatusAction("block")}
                          disabled={updatingStatus}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-semibold text-white bg-rose-600 hover:bg-rose-700 disabled:opacity-50 cursor-pointer"
                        >
                          <Ban className="w-4 h-4" />
                          Block
                        </button>
                      </div>
                    </div>

                    {selected.flags.length > 0 && (
                      <div className="bg-amber-50 border border-amber-200 rounded-lg p-3 flex items-start gap-2 text-sm text-amber-900">
                        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600" />
                        <div>
                          <span className="font-semibold">Warnings / Flags:</span>{" "}
                          {selected.flags.join(", ")}
                        </div>
                      </div>
                    )}

                    <div>
                      <label className="block text-xs font-semibold text-slate-600 mb-1">
                        Owner Notes
                      </label>
                      <textarea
                        rows={2}
                        value={notesInput}
                        onChange={(e) => setNotesInput(e.target.value)}
                        className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                        placeholder="Internal notes on verification or customer history..."
                      />
                    </div>

                    <div className="text-xs text-slate-500 flex flex-wrap items-center gap-4">
                      <span className="inline-flex items-center gap-1.5">
                        <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                        {selected.terms_accepted_at
                          ? `Rental terms accepted at ${new Date(selected.terms_accepted_at).toLocaleString()}`
                          : "Rental terms not yet accepted"}
                      </span>
                      {selected.selfie_code && (
                        <span>
                          Selfie Challenge Code: <strong>{selected.selfie_code}</strong>
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Every Screening Check (Pass / Warn / Fail) */}
                  <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-3">
                    <h3 className="text-base font-bold text-slate-900">
                      Automated Screening Checks
                    </h3>
                    {selected.checks.length === 0 ? (
                      <p className="text-sm text-slate-500">No verification checks recorded yet.</p>
                    ) : (
                      <div className="space-y-2">
                        {selected.checks.map((chk, idx) => (
                          <div
                            key={`${chk.step || "step"}-${chk.check}-${idx}`}
                            className={`flex items-start justify-between gap-3 p-3 rounded-lg border text-xs ${
                              CHECK_BADGE_MAP[chk.status] || "bg-slate-50 text-slate-800 border-slate-200"
                            }`}
                          >
                            <div className="flex items-start gap-2">
                              {chk.status === "pass" ? (
                                <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                              ) : chk.status === "warn" ? (
                                <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                              ) : (
                                <XCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                              )}
                              <div>
                                <div className="font-semibold">
                                  {chk.step ? `[${chk.step.toUpperCase()}] ` : ""}
                                  {chk.check}
                                </div>
                                <div className="mt-0.5 opacity-90">{chk.reason}</div>
                              </div>
                            </div>
                            <span className="uppercase font-bold text-[10px] px-2 py-0.5 rounded bg-white/70 border border-current shrink-0">
                              {chk.status}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Private Verification Docs (Front, Back, Selfie - Owner Only) */}
                  <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
                    <h3 className="text-base font-bold text-slate-900">
                      Private Verification Documents (Front, Back & Selfie — Owner Only)
                    </h3>
                    {selected.docs.length === 0 ? (
                      <p className="text-sm text-slate-500">No verification documents uploaded yet.</p>
                    ) : (
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                        {selected.docs.map((doc) => {
                          const docFlags = Array.isArray(doc.extracted?.flags)
                            ? (doc.extracted.flags as string[])
                            : [];
                          const docPassed = doc.extracted?.passed;
                          return (
                            <div
                              key={doc.id}
                              className="border border-slate-200 rounded-lg p-3 space-y-2 bg-slate-50/40"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-xs font-bold uppercase text-slate-800">
                                  {doc.kind}
                                </span>
                                {docPassed === true && (
                                  <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-emerald-100 text-emerald-800">
                                    PASSED
                                  </span>
                                )}
                                {docPassed === false && (
                                  <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-rose-100 text-rose-800">
                                    REJECTED
                                  </span>
                                )}
                              </div>
                              {doc.file_available ? (
                                <div className="rounded overflow-hidden border border-slate-200 bg-white">
                                  {/* eslint-disable-next-line @next/next/no-img-element */}
                                  <img
                                    src={`/api/backend/customers/docs/${doc.id}/file`}
                                    alt={`${doc.kind} verification photo`}
                                    className="w-full h-44 object-cover"
                                  />
                                </div>
                              ) : (
                                <div className="h-32 rounded border border-dashed border-slate-300 flex items-center justify-center text-xs text-slate-500 bg-slate-100">
                                  {doc.retention_deleted_at
                                    ? `Deleted per retention policy (${new Date(doc.retention_deleted_at).toLocaleDateString()})`
                                    : "File unavailable"}
                                </div>
                              )}
                              {docFlags.length > 0 && (
                                <div className="text-[11px] bg-amber-50 border border-amber-200 text-amber-900 rounded p-1.5">
                                  <strong>Warnings:</strong> {docFlags.join(", ")}
                                </div>
                              )}
                              {Object.keys(doc.extracted || {}).length > 0 && (
                                <div className="text-xs text-slate-600 space-y-0.5 pt-1">
                                  {doc.kind === "selfie" ? (
                                    <>
                                      <div>
                                        <strong>Code Read:</strong>{" "}
                                        {String(doc.extracted.code_read || "N/A")}
                                      </div>
                                      <div>
                                        <strong>Licence Masked:</strong>{" "}
                                        {String(doc.extracted.licence_masked || "N/A")}
                                      </div>
                                    </>
                                  ) : (
                                    <>
                                      <div>
                                        <strong>Name:</strong>{" "}
                                        {String(doc.extracted.name || "N/A")}
                                      </div>
                                      <div>
                                        <strong>Licence:</strong>{" "}
                                        {String(doc.extracted.licence_masked || "N/A")}
                                      </div>
                                      <div>
                                        <strong>DOB / Expiry:</strong>{" "}
                                        {String(doc.extracted.dob || "N/A")} /{" "}
                                        {String(doc.extracted.expiry || "N/A")}
                                      </div>
                                      <div>
                                        <strong>Classes:</strong>{" "}
                                        {Array.isArray(doc.extracted.vehicle_classes)
                                          ? (doc.extracted.vehicle_classes as string[]).join(", ") || "N/A"
                                          : "N/A"}
                                      </div>
                                    </>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Bookings & Dispute History */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
                      <h3 className="text-sm font-bold text-slate-900">Booking History</h3>
                      {selected.bookings.length === 0 ? (
                        <p className="text-xs text-slate-500">No bookings yet.</p>
                      ) : (
                        <div className="space-y-2">
                          {selected.bookings.map((b) => (
                            <Link
                              key={b.id}
                              href={`/bookings/${b.id}`}
                              className="block p-2.5 rounded-lg border border-slate-200 hover:bg-slate-50 text-xs"
                            >
                              <div className="font-semibold text-slate-900">
                                #{b.id} • {b.vehicle_name} ({b.status})
                              </div>
                              <div className="text-slate-500">
                                {b.start_date} to {b.end_date} • ₹{b.total_amount.toFixed(2)}
                              </div>
                            </Link>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
                      <h3 className="text-sm font-bold text-slate-900">Damage & Dispute History</h3>
                      {selected.disputes.length === 0 ? (
                        <p className="text-xs text-slate-500">No disputes recorded.</p>
                      ) : (
                        <div className="space-y-2">
                          {selected.disputes.map((d) => (
                            <Link
                              key={d.report_id}
                              href={`/bookings/${d.booking_id}`}
                              className="block p-2.5 rounded-lg border border-slate-200 hover:bg-slate-50 text-xs"
                            >
                              <div className="font-semibold text-slate-900">
                                Report #{d.report_id} (Booking #{d.booking_id})
                              </div>
                              <div className="text-slate-500">
                                Decision: {d.owner_decision} • Charge: ₹{Number(d.damage_charge || 0).toFixed(2)}
                              </div>
                            </Link>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </DashboardShell>
  );
}
