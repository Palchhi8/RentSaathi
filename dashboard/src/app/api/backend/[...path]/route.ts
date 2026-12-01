import { NextRequest, NextResponse } from "next/server";
import { API_URL } from "@/lib/config";

async function proxyRequest(req: NextRequest, { params }: { params: Promise<{ path: string[] }> }) {
  const { path } = await params;
  const targetPath = path.join("/");
  const searchParams = req.nextUrl.search;
  const targetUrl = `${API_URL}/${targetPath}${searchParams}`;

  const token = req.cookies.get("auth_token")?.value;

  const headers = new Headers();
  req.headers.forEach((value, key) => {
    // Exclude host and cookie to avoid header conflicts
    if (!["host", "cookie"].includes(key.toLowerCase())) {
      headers.set(key, value);
    }
  });

  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let body: BodyInit | undefined;
  if (req.method !== "GET" && req.method !== "HEAD") {
    body = await req.arrayBuffer();
  }

  try {
    const res = await fetch(targetUrl, {
      method: req.method,
      headers,
      body,
      cache: "no-store",
    });

    const resHeaders = new Headers();
    res.headers.forEach((val, key) => {
      resHeaders.set(key, val);
    });

    const data = await res.arrayBuffer();
    return new NextResponse(data, {
      status: res.status,
      statusText: res.statusText,
      headers: resHeaders,
    });
  } catch (error) {
    return NextResponse.json(
      { error: "Backend proxy request failed", detail: String(error) },
      { status: 502 }
    );
  }
}

export const GET = proxyRequest;
export const POST = proxyRequest;
export const PUT = proxyRequest;
export const PATCH = proxyRequest;
export const DELETE = proxyRequest;
