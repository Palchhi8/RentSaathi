import { NextResponse } from "next/server";
import { API_URL } from "@/lib/config";

export async function GET() {
  try {
    const res = await fetch(`${API_URL}/auth/status`, { cache: "no-store" });
    const data = await res.json();
    return NextResponse.json(data);
  } catch {
    return NextResponse.json({ owner_exists: false, error: "Backend unavailable" }, { status: 500 });
  }
}
