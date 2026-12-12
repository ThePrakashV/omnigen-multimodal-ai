"use client";

import { useEffect, useState } from "react";
import { API_URL } from "@/lib/config";
// Loaded here so that the install offer is caught on every page, also before login
import "@/lib/installPrompt";

// Phase 28B/C: registers the service worker and warns when the backend does not answer.

const CHECK_MS = 15_000;

export default function PwaBar() {
  const [backendDown, setBackendDown] = useState(false);

  useEffect(() => {
    // Not in "npm run dev": a worker would get in the way of development
    if (process.env.NODE_ENV !== "production" || !("serviceWorker" in navigator)) return;
    navigator.serviceWorker
      .register("/sw.js", { updateViaCache: "none" })
      .catch((err: unknown) => console.warn("Service worker not registered", err));
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function check() {
      let ok = false;
      try {
        const res = await fetch(`${API_URL}/health`, {
          cache: "no-store",
          signal: AbortSignal.timeout(10_000),
        });
        ok = res.ok;
      } catch {
        ok = false;
      }
      if (!cancelled) setBackendDown(!ok);
    }
    void check();
    const timer = window.setInterval(() => void check(), CHECK_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  if (!backendDown) return null;

  // At the top and click-through, so that it never covers a Send button
  return (
    <div className="pointer-events-none fixed inset-x-0 top-1 z-50 flex justify-center px-3">
      <p
        role="status"
        className="rounded-lg border border-amber-700 bg-amber-950 px-3 py-1 text-xs text-amber-200"
      >
        Backend offline. Server run aagudha check pannu.
      </p>
    </div>
  );
}