"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import DashboardShell from "@/components/DashboardShell";
import {
  AlertCircle,
  Bike,
  Calendar,
  Edit2,
  Loader2,
  Plus,
  Power,
  X,
} from "lucide-react";

interface Vehicle {
  id: number;
  name: string;
  type: string;
  price_per_day: number;
  active: boolean;
}

interface Booking {
  id: number;
  vehicle_id: number;
  customer_name: string;
  start_date: string;
  end_date: string;
  status: string;
}

const BLOCKING_STATUSES = ["advance_paid", "confirmed", "picked_up", "returned"];

export default function FleetPage() {
  const [vehicles, setVehicles] = useState<Vehicle[]>([]);
  const [bookings, setBookings] = useState<Booking[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Add / Edit modal form state
  const [showForm, setShowForm] = useState(false);
  const [editingVehicle, setEditingVehicle] = useState<Vehicle | null>(null);
  const [nameInput, setNameInput] = useState("");
  const [typeInput, setTypeInput] = useState("scooter");
  const [priceInput, setPriceInput] = useState("500");
  const [saving, setSaving] = useState(false);

  const router = useRouter();

  // Calendar range (14 days starting today) computed on client after data load
  const [calendarDays, setCalendarDays] = useState<string[]>([]);

  const loadFleetState = useCallback(async () => {
    try {
      const [vRes, bRes] = await Promise.all([
        fetch("/api/backend/vehicles"),
        fetch("/api/backend/bookings"),
      ]);
      if (vRes.status === 401 || bRes.status === 401) {
        return { unauthorized: true as const };
      }
      if (!vRes.ok) throw new Error("Failed to fetch vehicles");
      const vData = await vRes.json();
      const bData = bRes.ok ? await bRes.json() : null;
      return { unauthorized: false as const, vData, bData };
    } catch (err) {
      return {
        unauthorized: false as const,
        error: err instanceof Error ? err.message : "Error loading fleet data",
      };
    }
  }, []);

  const applyFleetResult = useCallback(
    (result: Awaited<ReturnType<typeof loadFleetState>>) => {
      if (result.unauthorized) {
        router.push("/login");
        return;
      }
      if ("error" in result && result.error) {
        setError(result.error);
      } else if ("vData" in result) {
        setError("");
        setCalendarDays(
          Array.from({ length: 14 }, (_, i) => {
            const d = new Date();
            d.setDate(d.getDate() + i);
            return d.toISOString().split("T")[0];
          })
        );
        setVehicles(result.vData);
        if (result.bData) setBookings(result.bData);
      }
      setLoading(false);
    },
    [router]
  );

  const fetchData = useCallback(async () => {
    applyFleetResult(await loadFleetState());
  }, [applyFleetResult, loadFleetState]);

  useEffect(() => {
    let cancelled = false;
    void loadFleetState().then((result) => {
      if (!cancelled) applyFleetResult(result);
    });
    return () => {
      cancelled = true;
    };
  }, [loadFleetState, applyFleetResult]);

  const openAddForm = () => {
    setEditingVehicle(null);
    setNameInput("");
    setTypeInput("scooter");
    setPriceInput("500");
    setShowForm(true);
  };

  const openEditForm = (v: Vehicle) => {
    setEditingVehicle(v);
    setNameInput(v.name);
    setTypeInput(v.type);
    setPriceInput(String(v.price_per_day));
    setShowForm(true);
  };

  const handleSaveVehicle = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError("");

    const payload = {
      name: nameInput.trim(),
      type: typeInput.trim().toLowerCase(),
      price_per_day: parseFloat(priceInput),
    };

    try {
      const url = editingVehicle
        ? `/api/backend/vehicles/${editingVehicle.id}`
        : "/api/backend/vehicles";
      const method = editingVehicle ? "PUT" : "POST";

      const res = await fetch(url, {
        method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.detail || "Failed to save vehicle");
      }

      setShowForm(false);
      await fetchData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error saving vehicle");
    } finally {
      setSaving(false);
    }
  };

  const handleToggleActive = async (v: Vehicle) => {
    setError("");
    try {
      const res = await fetch(`/api/backend/vehicles/${v.id}/active`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ active: !v.active }),
      });
      if (!res.ok) throw new Error("Failed to update vehicle status");
      await fetchData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error updating active status");
    }
  };

  const getBookingForCell = (vehicleId: number, dayStr: string): Booking | undefined => {
    return bookings.find((b) => {
      if (b.vehicle_id !== vehicleId) return false;
      if (!BLOCKING_STATUSES.includes(b.status)) return false;
      // Half-open interval [start_date, end_date) for visual calendar occupancy
      return dayStr >= b.start_date && dayStr < b.end_date;
    });
  };

  return (
    <DashboardShell>
      <div className="space-y-6">
        {/* Header */}
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-slate-900">Fleet & Calendar</h1>
            <p className="text-sm text-slate-500 mt-0.5">
              Add or edit scooters and bikes, manage active availability, and inspect upcoming bookings.
            </p>
          </div>
          <button
            onClick={openAddForm}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-indigo-600 hover:bg-indigo-700 cursor-pointer self-start sm:self-auto"
          >
            <Plus className="w-4 h-4" />
            Add Vehicle
          </button>
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-xl p-4 flex items-center gap-3 text-red-700 text-sm">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Add/Edit Modal */}
        {showForm && (
          <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4">
            <div className="bg-white rounded-xl shadow-lg max-w-md w-full p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-lg font-bold text-slate-900">
                  {editingVehicle ? "Edit Vehicle" : "Add New Vehicle"}
                </h2>
                <button
                  onClick={() => setShowForm(false)}
                  className="p-1 text-slate-400 hover:text-slate-600"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              <form onSubmit={handleSaveVehicle} className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">
                    Vehicle Name
                  </label>
                  <input
                    type="text"
                    required
                    value={nameInput}
                    onChange={(e) => setNameInput(e.target.value)}
                    placeholder="e.g. Honda Activa 6G"
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">
                    Type (normalized lowercase)
                  </label>
                  <input
                    type="text"
                    required
                    value={typeInput}
                    onChange={(e) => setTypeInput(e.target.value)}
                    placeholder="scooter or bike"
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">
                    Daily Rate (₹)
                  </label>
                  <input
                    type="number"
                    required
                    min="1"
                    step="1"
                    value={priceInput}
                    onChange={(e) => setPriceInput(e.target.value)}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                  />
                </div>

                <div className="flex justify-end gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => setShowForm(false)}
                    className="px-4 py-2 text-sm font-medium text-slate-700 bg-slate-100 rounded-lg hover:bg-slate-200 cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={saving}
                    className="px-4 py-2 text-sm font-semibold text-white bg-indigo-600 rounded-lg hover:bg-indigo-700 disabled:opacity-50 cursor-pointer"
                  >
                    {saving ? "Saving..." : "Save Vehicle"}
                  </button>
                </div>
              </form>
            </div>
          </div>
        )}

        {/* Loading */}
        {loading && (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex flex-col items-center justify-center gap-3 text-slate-500">
            <Loader2 className="w-7 h-7 animate-spin text-indigo-600" />
            <p className="text-sm">Loading fleet...</p>
          </div>
        )}

        {/* Empty State */}
        {!loading && vehicles.length === 0 && (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex flex-col items-center justify-center text-center">
            <div className="w-12 h-12 rounded-full bg-slate-100 flex items-center justify-center text-slate-400 mb-3">
              <Bike className="w-6 h-6" />
            </div>
            <h3 className="text-base font-semibold text-slate-900">
              No vehicles in your fleet yet
            </h3>
            <p className="text-sm text-slate-500 max-w-sm mt-1 mb-4">
              Add your first scooter or bike so customers can check live availability and book via chat.
            </p>
            <button
              onClick={openAddForm}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-indigo-600 hover:bg-indigo-700 cursor-pointer"
            >
              <Plus className="w-4 h-4" />
              Add First Vehicle
            </button>
          </div>
        )}

        {/* Fleet List & 14-Day Availability Calendar */}
        {!loading && vehicles.length > 0 && (
          <>
            {/* Fleet Table */}
            <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200">
                  <thead className="bg-slate-50">
                    <tr>
                      <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase">
                        Vehicle
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase">
                        Type
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase">
                        Price / Day
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-semibold text-slate-500 uppercase">
                        Status
                      </th>
                      <th className="px-6 py-3 text-right text-xs font-semibold text-slate-500 uppercase">
                        Actions
                      </th>
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-slate-200">
                    {vehicles.map((v) => (
                      <tr key={v.id} className="hover:bg-slate-50">
                        <td className="px-6 py-4 whitespace-nowrap text-sm font-semibold text-slate-900">
                          {v.name}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-slate-600 capitalize">
                          {v.type}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-sm text-slate-900 font-medium">
                          ₹{v.price_per_day.toFixed(2)}
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap">
                          <span
                            className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-medium ${
                              v.active
                                ? "bg-emerald-100 text-emerald-800"
                                : "bg-slate-200 text-slate-600"
                            }`}
                          >
                            {v.active ? "Active" : "Inactive"}
                          </span>
                        </td>
                        <td className="px-6 py-4 whitespace-nowrap text-right text-sm font-medium space-x-3">
                          <button
                            onClick={() => openEditForm(v)}
                            className="inline-flex items-center gap-1 text-indigo-600 hover:text-indigo-900 cursor-pointer"
                          >
                            <Edit2 className="w-3.5 h-3.5" />
                            Edit
                          </button>
                          <button
                            onClick={() => handleToggleActive(v)}
                            className={`inline-flex items-center gap-1 cursor-pointer ${
                              v.active
                                ? "text-amber-600 hover:text-amber-800"
                                : "text-emerald-600 hover:text-emerald-800"
                            }`}
                          >
                            <Power className="w-3.5 h-3.5" />
                            {v.active ? "Deactivate" : "Activate"}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Availability Calendar */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                  <Calendar className="w-5 h-5 text-indigo-600" />
                  14-Day Availability Calendar
                </h2>
                <div className="flex items-center gap-4 text-xs">
                  <span className="flex items-center gap-1.5">
                    <span className="w-3 h-3 rounded bg-emerald-100 border border-emerald-300 inline-block" />
                    Available
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-3 h-3 rounded bg-indigo-600 inline-block" />
                    Booked
                  </span>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="min-w-full border-collapse text-xs">
                  <thead>
                    <tr>
                      <th className="p-2 text-left font-semibold text-slate-700 border border-slate-200 bg-slate-50 min-w-[140px]">
                        Vehicle
                      </th>
                      {calendarDays.map((day) => (
                        <th
                          key={day}
                          className="p-2 text-center font-medium text-slate-600 border border-slate-200 bg-slate-50 min-w-[60px]"
                        >
                          {day.slice(5)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {vehicles.map((v) => (
                      <tr key={v.id}>
                        <td className="p-2 font-medium text-slate-900 border border-slate-200">
                          {v.name}
                          {!v.active && (
                            <span className="ml-1 text-[10px] text-slate-400">
                              (inactive)
                            </span>
                          )}
                        </td>
                        {calendarDays.map((day) => {
                          const booking = getBookingForCell(v.id, day);
                          return (
                            <td
                              key={day}
                              title={
                                booking
                                  ? `Booking #${booking.id} - ${booking.customer_name} (${booking.status})`
                                  : "Available"
                              }
                              className={`p-2 border border-slate-200 text-center ${
                                !v.active
                                  ? "bg-slate-100 text-slate-400"
                                  : booking
                                  ? "bg-indigo-600 text-white font-semibold"
                                  : "bg-emerald-50 text-emerald-700"
                              }`}
                            >
                              {!v.active ? "—" : booking ? `#${booking.id}` : "✓"}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </div>
    </DashboardShell>
  );
}
