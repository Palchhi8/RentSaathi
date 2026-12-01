"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import DashboardShell from "@/components/DashboardShell";
import {
  CalendarDays,
  ChevronRight,
  Filter,
  Loader2,
  AlertCircle,
  Inbox,
} from "lucide-react";

interface Booking {
  id: number;
  vehicle_id: number;
  customer_name: string;
  customer_channel: string;
  customer_chat_id: string;
  start_date: string;
  end_date: string;
  total_amount: number;
  advance_amount: number;
  status: string;
  report_token: string;
  created_at: string;
}

const STATUS_OPTIONS = [
  "all",
  "inquiry",
  "quoted",
  "advance_paid",
  "confirmed",
  "picked_up",
  "returned",
  "under_review",
  "closed",
  "cancelled",
];

const STATUS_BADGE_MAP: Record<string, string> = {
  inquiry: "bg-slate-100 text-slate-700",
  quoted: "bg-blue-100 text-blue-700",
  advance_paid: "bg-cyan-100 text-cyan-800",
  confirmed: "bg-indigo-100 text-indigo-800",
  picked_up: "bg-amber-100 text-amber-800",
  returned: "bg-purple-100 text-purple-800",
  under_review: "bg-rose-100 text-rose-800",
  closed: "bg-emerald-100 text-emerald-800",
  cancelled: "bg-gray-200 text-gray-600",
};

export default function BookingsPage() {
  const router = useRouter();
  const [bookings, setBookings] = useState<Booking[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>("");

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const qs =
          statusFilter && statusFilter !== "all"
            ? `?status=${encodeURIComponent(statusFilter)}`
            : "";
        const res = await fetch(`/api/backend/bookings${qs}`);
        if (cancelled) return;
        if (res.status === 401) {
          router.push("/login");
          return;
        }
        if (!res.ok) {
          throw new Error("Failed to fetch bookings");
        }
        const data = await res.json();
        if (!cancelled) {
          setError("");
          setBookings(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Error loading bookings.");
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [statusFilter, router]);

  return (
    <DashboardShell>
      <div className="space-y-6">
        {/* Header & Filter */}
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-slate-900">Bookings</h1>
            <p className="text-sm text-slate-500 mt-0.5">
              Manage customer rentals, inspection reviews, and invoices.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <Filter className="w-4 h-4 text-slate-500" />
            <label htmlFor="status-filter" className="text-sm font-medium text-slate-700">
              Status:
            </label>
            <select
              id="status-filter"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="bg-white border border-slate-300 rounded-lg px-3 py-1.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500 capitalize"
            >
              {STATUS_OPTIONS.map((st) => (
                <option key={st} value={st}>
                  {st === "all" ? "All Statuses" : st.replace("_", " ")}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Loading State */}
        {loading && (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex flex-col items-center justify-center gap-3 text-slate-500">
            <Loader2 className="w-7 h-7 animate-spin text-indigo-600" />
            <p className="text-sm">Loading bookings...</p>
          </div>
        )}

        {/* Error State */}
        {!loading && error && (
          <div className="bg-red-50 border border-red-200 rounded-xl p-6 flex items-center gap-3 text-red-700">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <div className="text-sm">{error}</div>
          </div>
        )}

        {/* Empty State */}
        {!loading && !error && bookings.length === 0 && (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex flex-col items-center justify-center text-center">
            <div className="w-12 h-12 rounded-full bg-slate-100 flex items-center justify-center text-slate-400 mb-3">
              <Inbox className="w-6 h-6" />
            </div>
            <h3 className="text-base font-semibold text-slate-900">
              No bookings found
            </h3>
            <p className="text-sm text-slate-500 max-w-sm mt-1">
              {statusFilter === "all"
                ? "When customers book scooters or bikes through Telegram, their bookings will appear here."
                : `No bookings currently have the "${statusFilter.replace("_", " ")}" status.`}
            </p>
          </div>
        )}

        {/* Bookings Table */}
        {!loading && !error && bookings.length > 0 && (
          <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200">
                <thead className="bg-slate-50">
                  <tr>
                    <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">
                      Booking
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">
                      Customer
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">
                      Dates
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">
                      Total / Advance
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">
                      Status
                    </th>
                    <th className="px-6 py-3 text-right text-xs font-semibold text-slate-500 uppercase tracking-wider">
                      Action
                    </th>
                  </tr>
                </thead>
                <tbody className="bg-white divide-y divide-slate-200">
                  {bookings.map((b) => (
                    <tr
                      key={b.id}
                      className="hover:bg-slate-50 transition-colors"
                    >
                      <td className="px-6 py-4 whitespace-nowrap text-sm font-semibold text-slate-900">
                        #{b.id}
                        <span className="block text-xs font-normal text-slate-500">
                          Vehicle #{b.vehicle_id}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <div className="text-sm font-medium text-slate-900">
                          {b.customer_name}
                        </div>
                        <div className="text-xs text-slate-500 capitalize">
                          {b.customer_channel} ({b.customer_chat_id})
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-sm text-slate-700">
                        <div className="flex items-center gap-1.5">
                          <CalendarDays className="w-3.5 h-3.5 text-slate-400" />
                          <span>
                            {b.start_date} → {b.end_date}
                          </span>
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-sm text-slate-900">
                        <div className="font-medium">₹{b.total_amount.toFixed(2)}</div>
                        <div className="text-xs text-slate-500">
                          Adv: ₹{b.advance_amount.toFixed(2)}
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span
                          className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium capitalize ${
                            STATUS_BADGE_MAP[b.status] || "bg-slate-100 text-slate-700"
                          }`}
                        >
                          {b.status.replace("_", " ")}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-right text-sm font-medium">
                        <Link
                          href={`/bookings/${b.id}`}
                          className="inline-flex items-center gap-1 text-indigo-600 hover:text-indigo-900 font-semibold"
                        >
                          View
                          <ChevronRight className="w-4 h-4" />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </DashboardShell>
  );
}
