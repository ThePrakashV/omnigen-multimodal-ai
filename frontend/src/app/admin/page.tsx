"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect } from "react";
import AdminDashboard from "@/components/AdminDashboard";
import AppNav from "@/components/AppNav";
import { useAuth } from "@/context/AuthContext";

export default function AdminPage() {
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

  const isAdmin = user.role === "admin";

  return (
    <main className="mx-auto flex min-h-dvh max-w-5xl flex-col gap-4 p-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold">OmniGen Admin</h1>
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

      {isAdmin ? (
        <AdminDashboard token={token} onAuthExpired={handleAuthExpired} />
      ) : (
        <p className="rounded-lg border border-amber-900 bg-amber-950/40 p-4 text-sm text-amber-300">
          Intha page admin-ku mattum. Admin email-la login pannu.
        </p>
      )}
    </main>
  );
}