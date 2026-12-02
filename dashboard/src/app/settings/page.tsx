"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import DashboardShell from "@/components/DashboardShell";
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  CreditCard,
  Link as LinkIcon,
  Loader2,
  MessageSquare,
  Save,
  Send,
} from "lucide-react";

interface ShopSettings {
  shop_name: string;
  advance_percent: number;
  currency: string;
  rate_limit_per_minute: number;
  daily_llm_call_cap: number;
  verification_required: boolean;
  deposit_amount: number;
  id_retention_days: number;
  rental_terms_text: string;
  allowed_vehicle_classes: string[];
}

interface IntegrationStatusData {
  llm: { status: string; model: string };
  telegram: { status: string; chat_linked: boolean; telegram_chat_id: string | null };
  razorpay: { status: string; is_test_mode: boolean };
  whatsapp: { status: string };
}

export default function SettingsPage() {
  const [settingsForm, setSettingsForm] = useState<ShopSettings>({
    shop_name: "",
    advance_percent: 20,
    currency: "INR",
    rate_limit_per_minute: 10,
    daily_llm_call_cap: 500,
    verification_required: false,
    deposit_amount: 0,
    id_retention_days: 30,
    rental_terms_text: "",
    allowed_vehicle_classes: [],
  });
  const [allowedClassesText, setAllowedClassesText] = useState("");

  const [integrations, setIntegrations] = useState<IntegrationStatusData | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState("");
  const [error, setError] = useState("");

  // Telegram Link Code State
  const [linkCode, setLinkCode] = useState<string>("");
  const [generatingCode, setGeneratingCode] = useState(false);

  const router = useRouter();

  // Test Action Feedback
  const [testResults, setTestResults] = useState<Record<string, { success: boolean; message: string }>>({});
  const [testingKey, setTestingKey] = useState<string>("");

  const loadSettingsState = useCallback(async () => {
    try {
      const [sRes, iRes] = await Promise.all([
        fetch("/api/backend/settings"),
        fetch("/api/backend/integrations/status"),
      ]);
      if (sRes.status === 401) {
        return { unauthorized: true as const };
      }
      if (!sRes.ok) throw new Error("Failed to load settings");
      const sData = await sRes.json();
      const iData = iRes.ok ? await iRes.json() : null;
      return { unauthorized: false as const, sData, iData };
    } catch (err) {
      return {
        unauthorized: false as const,
        error: err instanceof Error ? err.message : "Error loading settings",
      };
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    void loadSettingsState().then((result) => {
      if (cancelled) return;
      if (result.unauthorized) {
        router.push("/login");
        return;
      }
      if ("error" in result && result.error) {
        setError(result.error);
      } else if ("sData" in result) {
        setError("");
        setSettingsForm(result.sData);
        const clsList = Array.isArray(result.sData?.allowed_vehicle_classes)
          ? result.sData.allowed_vehicle_classes
          : [];
        setAllowedClassesText(clsList.join(", "));
        if (result.iData) setIntegrations(result.iData);
      }
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [loadSettingsState, router]);

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setSaveMessage("");
    setError("");

    try {
      const parsedClasses = allowedClassesText
        .split(",")
        .map((c) => c.trim().toUpperCase())
        .filter(Boolean);
      const res = await fetch("/api/backend/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...settingsForm,
          allowed_vehicle_classes: parsedClasses,
        }),
      });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.detail || "Failed to save settings");
      }
      setSaveMessage("Settings saved successfully.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSaving(false);
    }
  };

  const handleGenerateLinkCode = async () => {
    setGeneratingCode(true);
    setError("");
    try {
      const res = await fetch("/api/backend/owner/link-code", { method: "POST" });
      if (!res.ok) throw new Error("Failed to generate link code");
      const data = await res.json();
      setLinkCode(data.code);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Error generating code");
    } finally {
      setGeneratingCode(false);
    }
  };

  const runIntegrationTest = async (service: "telegram" | "razorpay" | "llm") => {
    setTestingKey(service);
    try {
      const res = await fetch(`/api/backend/integrations/test/${service}`, {
        method: "POST",
      });
      const data = await res.json();
      setTestResults((prev) => ({
        ...prev,
        [service]: {
          success: Boolean(data.success),
          message: data.message || "Completed.",
        },
      }));
    } catch {
      setTestResults((prev) => ({
        ...prev,
        [service]: {
          success: false,
          message: "Failed to run test request.",
        },
      }));
    } finally {
      setTestingKey("");
    }
  };

  const renderStatusBadge = (statusVal: string) => {
    if (statusVal === "live") {
      return (
        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-800">
          Live
        </span>
      );
    }
    if (statusVal === "test") {
      return (
        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-100 text-amber-800">
          Test mode
        </span>
      );
    }
    return (
      <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-slate-200 text-slate-700">
        Not configured
      </span>
    );
  };

  return (
    <DashboardShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Settings & Integrations</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Configure shop rules, link your Telegram chat, and monitor live integration health.
          </p>
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-xl p-4 flex items-center gap-3 text-red-700 text-sm">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {saveMessage && (
          <div className="bg-emerald-50 border border-emerald-200 rounded-xl p-4 flex items-center gap-3 text-emerald-800 text-sm">
            <CheckCircle2 className="w-5 h-5 shrink-0" />
            <span>{saveMessage}</span>
          </div>
        )}

        {loading ? (
          <div className="bg-white border border-slate-200 rounded-xl p-12 flex flex-col items-center justify-center gap-3 text-slate-500">
            <Loader2 className="w-7 h-7 animate-spin text-indigo-600" />
            <p className="text-sm">Loading settings...</p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Shop Settings Form */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-5">
              <h2 className="text-lg font-bold text-slate-900">Shop Configuration</h2>
              <form onSubmit={handleSaveSettings} className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">
                    Shop Name
                  </label>
                  <input
                    type="text"
                    required
                    value={settingsForm.shop_name}
                    onChange={(e) =>
                      setSettingsForm({ ...settingsForm, shop_name: e.target.value })
                    }
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                  />
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1">
                      Advance Percent (%)
                    </label>
                    <input
                      type="number"
                      min="1"
                      max="100"
                      required
                      value={settingsForm.advance_percent}
                      onChange={(e) =>
                        setSettingsForm({
                          ...settingsForm,
                          advance_percent: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                    />
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1">
                      Currency
                    </label>
                    <input
                      type="text"
                      required
                      maxLength={5}
                      value={settingsForm.currency}
                      onChange={(e) =>
                        setSettingsForm({ ...settingsForm, currency: e.target.value })
                      }
                      className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900 uppercase"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1">
                      Rate Limit / Minute
                    </label>
                    <input
                      type="number"
                      min="1"
                      required
                      value={settingsForm.rate_limit_per_minute}
                      onChange={(e) =>
                        setSettingsForm({
                          ...settingsForm,
                          rate_limit_per_minute: parseInt(e.target.value, 10) || 10,
                        })
                      }
                      className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                    />
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1">
                      Daily LLM Call Cap
                    </label>
                    <input
                      type="number"
                      min="1"
                      required
                      value={settingsForm.daily_llm_call_cap}
                      onChange={(e) =>
                        setSettingsForm({
                          ...settingsForm,
                          daily_llm_call_cap: parseInt(e.target.value, 10) || 500,
                        })
                      }
                      className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                    />
                  </div>
                </div>

                {/* Customer Verification & Deposit Settings */}
                <div className="pt-4 border-t border-slate-200 space-y-4">
                  <h3 className="text-sm font-bold text-slate-800 uppercase tracking-wide">
                    Verification, Deposit & Terms
                  </h3>

                  <label className="flex items-center gap-2.5 text-sm font-medium text-slate-800 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(settingsForm.verification_required)}
                      onChange={(e) =>
                        setSettingsForm({
                          ...settingsForm,
                          verification_required: e.target.checked,
                        })
                      }
                      className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                    Require customer phone, driving licence, selfie & terms acceptance before booking confirmation
                  </label>

                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <label className="block text-sm font-medium text-slate-700 mb-1">
                        Security Deposit ({settingsForm.currency || "INR"})
                      </label>
                      <input
                        type="number"
                        min="0"
                        step="50"
                        value={settingsForm.deposit_amount}
                        onChange={(e) =>
                          setSettingsForm({
                            ...settingsForm,
                            deposit_amount: parseFloat(e.target.value) || 0,
                          })
                        }
                        className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-sm font-medium text-slate-700 mb-1">
                        ID Retention Days
                      </label>
                      <input
                        type="number"
                        min="1"
                        required
                        value={settingsForm.id_retention_days}
                        onChange={(e) =>
                          setSettingsForm({
                            ...settingsForm,
                            id_retention_days: parseInt(e.target.value, 10) || 30,
                          })
                        }
                        className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1">
                      Allowed Vehicle Classes (comma-separated, leave blank to flag for owner review)
                    </label>
                    <input
                      type="text"
                      value={allowedClassesText}
                      onChange={(e) => setAllowedClassesText(e.target.value)}
                      placeholder="e.g. MCWG, MCWOG, LMV"
                      className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900 uppercase"
                    />
                  </div>

                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1">
                      Rental Terms Text (shown to customer before confirmation)
                    </label>
                    <textarea
                      rows={4}
                      value={settingsForm.rental_terms_text}
                      onChange={(e) =>
                        setSettingsForm({
                          ...settingsForm,
                          rental_terms_text: e.target.value,
                        })
                      }
                      placeholder="Enter rental rules, helmet requirements, fuel policy, late return charges..."
                      className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm text-slate-900"
                    />
                  </div>
                </div>

                <button
                  type="submit"
                  disabled={saving}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 cursor-pointer"
                >
                  {saving ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Save className="w-4 h-4" />
                  )}
                  Save Settings
                </button>
              </form>
            </div>

            {/* Right Column: Link Telegram + Integrations Status */}
            <div className="space-y-6">
              {/* Link Telegram Card */}
              <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                    <LinkIcon className="w-5 h-5 text-indigo-600" />
                    Link Owner Telegram
                  </h2>
                  {integrations?.telegram.chat_linked ? (
                    <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-800">
                      Linked (Chat {integrations.telegram.telegram_chat_id})
                    </span>
                  ) : (
                    <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-100 text-amber-800">
                      Not linked
                    </span>
                  )}
                </div>

                <p className="text-sm text-slate-600">
                  Link your Telegram account to receive instant customer escalations, pickup alerts, and AI damage review buttons.
                </p>

                <button
                  onClick={handleGenerateLinkCode}
                  disabled={generatingCode}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
                >
                  {generatingCode && <Loader2 className="w-4 h-4 animate-spin" />}
                  Link Telegram
                </button>

                {linkCode && (
                  <div className="mt-3 p-4 rounded-lg bg-indigo-50 border border-indigo-200 space-y-2">
                    <div className="text-xs font-semibold uppercase text-indigo-800">
                      One-Time Link Code (Expires in 10 mins)
                    </div>
                    <div className="text-2xl font-mono font-bold tracking-widest text-indigo-950">
                      {linkCode}
                    </div>
                    <div className="text-xs text-indigo-900 pt-1">
                      Send this exact message to your RentSaathi Telegram bot:
                    </div>
                    <code className="block bg-white px-3 py-2 rounded border border-indigo-200 font-mono text-sm text-slate-900 select-all">
                      /link {linkCode}
                    </code>
                  </div>
                )}
              </div>

              {/* Integration Status Panel */}
              <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
                <h2 className="text-lg font-bold text-slate-900">
                  Integration Health & Live Tests
                </h2>

                <div className="divide-y divide-slate-100">
                  {/* LLM */}
                  <div className="py-3 space-y-2">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2.5">
                        <Cpu className="w-4 h-4 text-slate-500" />
                        <div>
                          <div className="text-sm font-semibold text-slate-900">
                            LLM Vision & Booking Agent
                          </div>
                          <div className="text-xs text-slate-500">
                            Model: {integrations?.llm.model || "gemini-2.5-flash"}
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center gap-3">
                        {renderStatusBadge(integrations?.llm.status || "not_configured")}
                        <button
                          onClick={() => runIntegrationTest("llm")}
                          disabled={testingKey === "llm"}
                          className="px-3 py-1 text-xs font-semibold text-indigo-600 border border-indigo-200 rounded-md hover:bg-indigo-50 cursor-pointer"
                        >
                          {testingKey === "llm" ? "Testing..." : "Test LLM"}
                        </button>
                      </div>
                    </div>
                    {testResults.llm && (
                      <div
                        className={`text-xs p-2 rounded ${
                          testResults.llm.success
                            ? "bg-emerald-50 text-emerald-800"
                            : "bg-rose-50 text-rose-800"
                        }`}
                      >
                        {testResults.llm.message}
                      </div>
                    )}
                  </div>

                  {/* Telegram */}
                  <div className="py-3 space-y-2">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2.5">
                        <Send className="w-4 h-4 text-slate-500" />
                        <div>
                          <div className="text-sm font-semibold text-slate-900">
                            Telegram Bot
                          </div>
                          <div className="text-xs text-slate-500">
                            Polling & Owner Alerts
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center gap-3">
                        {renderStatusBadge(integrations?.telegram.status || "not_configured")}
                        <button
                          onClick={() => runIntegrationTest("telegram")}
                          disabled={testingKey === "telegram"}
                          className="px-3 py-1 text-xs font-semibold text-indigo-600 border border-indigo-200 rounded-md hover:bg-indigo-50 cursor-pointer"
                        >
                          {testingKey === "telegram" ? "Sending..." : "Test Telegram"}
                        </button>
                      </div>
                    </div>
                    {testResults.telegram && (
                      <div
                        className={`text-xs p-2 rounded ${
                          testResults.telegram.success
                            ? "bg-emerald-50 text-emerald-800"
                            : "bg-rose-50 text-rose-800"
                        }`}
                      >
                        {testResults.telegram.message}
                      </div>
                    )}
                  </div>

                  {/* Razorpay */}
                  <div className="py-3 space-y-2">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2.5">
                        <CreditCard className="w-4 h-4 text-slate-500" />
                        <div>
                          <div className="text-sm font-semibold text-slate-900">
                            Razorpay Payments
                          </div>
                          <div className="text-xs text-slate-500">
                            Detected dynamically from API key prefix
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center gap-3">
                        {renderStatusBadge(integrations?.razorpay.status || "not_configured")}
                        <button
                          onClick={() => runIntegrationTest("razorpay")}
                          disabled={testingKey === "razorpay"}
                          className="px-3 py-1 text-xs font-semibold text-indigo-600 border border-indigo-200 rounded-md hover:bg-indigo-50 cursor-pointer"
                        >
                          {testingKey === "razorpay" ? "Verifying..." : "Verify Keys"}
                        </button>
                      </div>
                    </div>
                    {testResults.razorpay && (
                      <div
                        className={`text-xs p-2 rounded ${
                          testResults.razorpay.success
                            ? "bg-emerald-50 text-emerald-800"
                            : "bg-rose-50 text-rose-800"
                        }`}
                      >
                        {testResults.razorpay.message}
                      </div>
                    )}
                  </div>

                  {/* WhatsApp */}
                  <div className="py-3 flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <MessageSquare className="w-4 h-4 text-slate-500" />
                      <div>
                        <div className="text-sm font-semibold text-slate-900">
                          WhatsApp Channel
                        </div>
                        <div className="text-xs text-slate-500">
                          Adapter ready (future channel)
                        </div>
                      </div>
                    </div>
                    {renderStatusBadge(integrations?.whatsapp.status || "not_configured")}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </DashboardShell>
  );
}
