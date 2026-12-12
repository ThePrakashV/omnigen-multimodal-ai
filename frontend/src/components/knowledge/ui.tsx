import type { ReactNode } from "react";

export const button =
  "rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-40";

export const field =
  "rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm outline-none focus:border-indigo-500";

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
      <h2 className="mb-3 text-sm font-semibold text-slate-200">{title}</h2>
      {children}
    </section>
  );
}