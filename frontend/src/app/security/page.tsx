"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect } from "react";
import AppNav from "@/components/AppNav";
import SecurityPanel from "@/components/SecurityPanel";
import { useAuth } from "@/context/AuthContext";

export default function SecurityPage() {
  const { token, user, ready, logout } = useAuth();
  const router = useRouter();

  const handleAuthExpired = useCallback(() => {
    logout();
    router.replace("/login");
  }, [logout, router]);

  useEffect(() => {
    if (ready && !token) {
      router.replace("/login");
    }
  }, [ready, token, router]);

  if (!ready || !token || !user) {
    return (
      <main className="flex min-h-screen items-center justify-center text-slate-400">
        Loading...
      </main>
    );
  }

  return (
    <main className="mx-auto flex min-h-dvh max-w-5xl flex-col gap-4 p-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold">OmniGen Security & Privacy</h1>
          <p className="text-xs text-slate-400">
            {user.email} ({user.role})
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <AppNav />
          <button
            onClick={handleAuthExpired}
            className="rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800"
          >
            Logout
          </button>
        </div>
      </header>

      <SecurityPanel
        token={token}
        isAdmin={user.role === "admin"}
        onAuthExpired={handleAuthExpired}
      />
    </main>
  );
}