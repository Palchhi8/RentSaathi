"use client";

import React, { Suspense, useEffect, useState, use } from "react";
import { API_URL } from "@/lib/config";
import {
  AlertCircle,
  Bike,
  CalendarDays,
  CheckCircle2,
  Download,
  Loader2,
  ShieldCheck,
} from "lucide-react";

interface DamageFinding {
  angle: string;
  new_damage: boolean;
  description?: string;
  location?: string;
  confidence: number;
  highlight_path?: string;
}

interface PublicReportData {
  booking_id: number;
  vehicle_name: string;
  vehicle_type: string;
  start_date: string;
  end_date: string;
  status: string;
  total_amount: number;
  advance_amount: number;
  report_token: string;
  created_at: string;
  damage_findings?: string | null;
  confidence?: number | null;
  damage_charge?: number | null;
  owner_decision?: string | null;
  pickup_photos: Record<string, string>;
  return_photos: Record<string, string>;
}

const ANGLES = ["front", "back", "left", "right", "closeup"];

function PublicReportContent({
  params,
}: {
  params: Promise<{ token: string }>;
}) {
  const resolvedParams = use(params);
  const token = resolvedParams.token;

  const [report, setReport] = useState<PublicReportData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_URL}/public/report/${encodeURIComponent(token)}`)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error("Inspection report not found or token is invalid.");
        }
        return res.json();
      })
      .then((data: PublicReportData) => {
        setReport(data);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Error loading report");
      })
      .finally(() => {
        setLoading(false);
      });
  }, [token]);

  let parsedFindings: DamageFinding[] = [];
  if (report?.damage_findings) {
    try {
      parsedFindings = JSON.parse(report.damage_findings);
    } catch {
      parsedFindings = [];
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 py-8 px-4 sm:px-6 lg:px-8">
      <div className="max-w-4xl mx-auto space-y-6">
        {/* Public Header */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="bg-indigo-600 text-white p-2.5 rounded-xl">
              <Bike className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-slate-900">
                RentSaathi Vehicle Inspection Report
              </h1>
              <p className="text-xs text-slate-500 flex items-center gap-1 mt-0.5">
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                Verified Read-Only Evidence Record
              </p>
            </div>
          </div>

          {report && (
            <a
              href={`${API_URL}/bookings/${report.booking_id}/invoice?token=${encodeURIComponent(token)}`}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-semibold text-white bg-indigo-600 rounded-lg hover:bg-indigo-700 self-start sm:self-auto"
            >
              <Download className="w-4 h-4" />
              Download Invoice PDF
            </a>
          )}
        </div>

        {loading && (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex flex-col items-center justify-center gap-3 text-slate-500">
            <Loader2 className="w-7 h-7 animate-spin text-indigo-600" />
            <p className="text-sm">Loading verified evidence report...</p>
          </div>
        )}

        {!loading && error && (
          <div className="bg-red-50 border border-red-200 rounded-xl p-6 flex items-center gap-3 text-red-700">
            <AlertCircle className="w-6 h-6 shrink-0" />
            <div>
              <h3 className="font-semibold text-sm">Report Unavailable</h3>
              <p className="text-sm mt-0.5">{error}</p>
            </div>
          </div>
        )}

        {!loading && report && (
          <>
            {/* Summary */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
                <div>
                  <span className="text-slate-500 block">Vehicle</span>
                  <span className="font-bold text-slate-900">{report.vehicle_name}</span>
                  <span className="block text-xs text-slate-500 capitalize">
                    {report.vehicle_type}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Rental Dates</span>
                  <span className="font-semibold text-slate-900 flex items-center gap-1">
                    <CalendarDays className="w-3.5 h-3.5 text-slate-400" />
                    {report.start_date} → {report.end_date}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Rental / Advance</span>
                  <span className="font-semibold text-slate-900">
                    ₹{report.total_amount.toFixed(2)}
                  </span>
                  <span className="block text-xs text-slate-500">
                    Adv paid: ₹{report.advance_amount.toFixed(2)}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Status</span>
                  <span className="inline-flex px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-100 text-indigo-800 capitalize mt-1">
                    {report.status.replace("_", " ")}
                  </span>
                </div>
              </div>
            </div>

            {/* Damage Verdict */}
            {report.damage_findings && (
              <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
                  <div>
                    <h2 className="text-lg font-bold text-slate-900">
                      AI Referee & Owner Settlement
                    </h2>
                    <p className="text-sm text-slate-600 mt-0.5">
                      Owner Decision:{" "}
                      <strong className="capitalize text-slate-900">
                        {report.owner_decision || "pending"}
                      </strong>{" "}
                      • Confidence:{" "}
                      <strong>
                        {report.confidence !== null && report.confidence !== undefined
                          ? `${Math.round(report.confidence * 100)}%`
                          : "N/A"}
                      </strong>
                    </p>
                  </div>
                  <div className="bg-slate-50 border border-slate-200 rounded-lg px-4 py-2 text-right">
                    <span className="block text-xs text-slate-500">
                      Approved Damage Charge
                    </span>
                    <span className="text-lg font-bold text-slate-900">
                      ₹{(report.damage_charge || 0).toFixed(2)}
                    </span>
                  </div>
                </div>

                {parsedFindings.length > 0 && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {parsedFindings.map((f, idx) => (
                      <div
                        key={idx}
                        className={`border rounded-lg p-4 space-y-2 ${
                          f.new_damage
                            ? "border-rose-200 bg-rose-50/40"
                            : "border-slate-200 bg-slate-50/50"
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-bold uppercase text-slate-800">
                            {f.angle}
                          </span>
                          <span
                            className={`text-xs font-semibold px-2 py-0.5 rounded-full flex items-center gap-1 ${
                              f.new_damage
                                ? "bg-rose-100 text-rose-800"
                                : "bg-emerald-100 text-emerald-800"
                            }`}
                          >
                            {!f.new_damage && <CheckCircle2 className="w-3 h-3" />}
                            {f.new_damage ? "New Damage Flagged" : "Clean"}
                          </span>
                        </div>
                        {f.description && (
                          <p className="text-xs text-slate-600">{f.description}</p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Side-by-Side Pickup & Return Photos */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-5">
              <h2 className="text-lg font-bold text-slate-900">
                Pickup & Return Evidence Photos
              </h2>

              <div className="space-y-6">
                {ANGLES.map((angle) => {
                  const pickupPath = report.pickup_photos?.[angle];
                  const returnPath = report.return_photos?.[angle];
                  return (
                    <div
                      key={angle}
                      className="border border-slate-200 rounded-xl p-4 bg-slate-50/40"
                    >
                      <h3 className="text-xs font-bold uppercase text-slate-600 mb-3">
                        {angle}
                      </h3>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                          <span className="block text-xs font-medium text-slate-500 mb-1">
                            Pickup
                          </span>
                          {pickupPath ? (
                            <img
                              src={`${API_URL}/files/${pickupPath}?token=${encodeURIComponent(token)}`}
                              alt={`Pickup ${angle}`}
                              className="w-full h-52 object-cover rounded-lg border border-slate-200 bg-white"
                            />
                          ) : (
                            <div className="w-full h-52 rounded-lg border border-dashed border-slate-300 flex items-center justify-center text-xs text-slate-400 bg-white">
                              Not available
                            </div>
                          )}
                        </div>
                        <div>
                          <span className="block text-xs font-medium text-slate-500 mb-1">
                            Return
                          </span>
                          {returnPath ? (
                            <img
                              src={`${API_URL}/files/${returnPath}?token=${encodeURIComponent(token)}`}
                              alt={`Return ${angle}`}
                              className="w-full h-52 object-cover rounded-lg border border-slate-200 bg-white"
                            />
                          ) : (
                            <div className="w-full h-52 rounded-lg border border-dashed border-slate-300 flex items-center justify-center text-xs text-slate-400 bg-white">
                              Not available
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
    </div>
  );
}

export default function PublicReportPage({
  params,
}: {
  params: Promise<{ token: string }>;
}) {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-slate-50 flex items-center justify-center">
          <Loader2 className="w-7 h-7 animate-spin text-indigo-600" />
        </div>
      }
    >
      <PublicReportContent params={params} />
    </Suspense>
  );
}
