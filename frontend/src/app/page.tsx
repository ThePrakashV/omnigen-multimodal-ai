"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { useAuth } from "@/context/AuthContext";

export default function HomePage() {
  const { token, ready } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!ready) return;
    router.replace(token ? "/chat" : "/login");
  }, [ready, token, router]);

  return (
    <main className="flex min-h-screen items-center justify-center text-slate-400">
      Loading...
    </main>
  );
}