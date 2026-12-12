"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent } from "react";
import { useAuth } from "@/context/AuthContext";
import { ApiError } from "@/lib/api";

export default function AuthForm({ mode }: { mode: "login" | "register" }) {
  const { token, ready, login, register } = useAuth();
  const router = useRouter();
  const isRegister = mode === "register";

  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Already logged in -> go to chat.
  useEffect(() => {
    if (ready && token) {
      router.replace("/chat");
    }
  }, [ready, token, router]);

  async function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (isRegister) {
        await register(email.trim(), fullName.trim(), password);
      } else {
        await login(email.trim(), password);
      }
      router.replace("/chat");
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Edho thappu nadandhuduchu. Marubadi try pannu.",
      );
    } finally {
      setBusy(false);
    }
  }

  const inputClass =
    "w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-indigo-500";

  return (
    <main className="flex min-h-screen items-center justify-center px-4">
      <form
        onSubmit={onSubmit}
        className="w-full max-w-sm space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 shadow-xl"
      >
        <h1 className="text-2xl font-semibold">
          {isRegister ? "Create account" : "Sign in to OmniGen"}
        </h1>

        {isRegister && (
          <div className="space-y-1">
            <label htmlFor="fullName" className="text-sm text-slate-400">
              Full name
            </label>
            <input
              id="fullName"
              type="text"
              required
              minLength={1}
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              className={inputClass}
            />
          </div>
        )}

        <div className="space-y-1">
          <label htmlFor="email" className="text-sm text-slate-400">
            Email
          </label>
          <input
            id="email"
            type="email"
            required
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className={inputClass}
          />
        </div>

        <div className="space-y-1">
          <label htmlFor="password" className="text-sm text-slate-400">
            Password (8 to 72 characters)
          </label>
          <input
            id="password"
            type="password"
            required
            minLength={8}
            maxLength={72}
            autoComplete={isRegister ? "new-password" : "current-password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className={inputClass}
          />
        </div>

        {error && (
          <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
            {error}
          </p>
        )}

        <button
          type="submit"
          disabled={busy}
          className="w-full rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
        >
          {busy ? "Please wait..." : isRegister ? "Register" : "Login"}
        </button>

        <p className="text-center text-sm text-slate-400">
          {isRegister ? (
            <>
              Already have an account?{" "}
              <Link href="/login" className="text-indigo-400 hover:underline">
                Login
              </Link>
            </>
          ) : (
            <>
              New here?{" "}
              <Link href="/register" className="text-indigo-400 hover:underline">
                Register
              </Link>
            </>
          )}
        </p>
      </form>
    </main>
  );
}