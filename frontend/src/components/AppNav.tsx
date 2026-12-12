"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { useAuth } from "@/context/AuthContext";
import { useInstallApp } from "@/lib/installPrompt";

// One navigation bar for every page (Phase 18). Admin link only for admins.
const LINKS = [
  { href: "/chat", label: "Chat" },
  { href: "/vision", label: "Vision" },
  { href: "/images", label: "Images" },
  { href: "/data", label: "Data" },
  { href: "/agents", label: "Agents" },
  { href: "/collab", label: "Multi-Model" },
  { href: "/plugins", label: "Plugins" },
  { href: "/workflows", label: "Workflows" },
  { href: "/tasks", label: "Tasks" },
  { href: "/workspaces", label: "Workspaces" },
  { href: "/simulation", label: "Simulation" },
  { href: "/voice", label: "Voice" },
  { href: "/assistant", label: "Assistant" },
  { href: "/reasoning", label: "Reasoning" },
  { href: "/neurosymbolic", label: "Neuro-Symbolic" },
  { href: "/multimodal", label: "Multimodal" },
  { href: "/ml-lab", label: "ML Lab" },
  { href: "/dl-studio", label: "DL Studio" },
  { href: "/models", label: "Models" },
  { href: "/knowledge", label: "Knowledge" },
  { href: "/security", label: "Security" },
];

export default function AppNav() {
  const pathname = usePathname();
  const { user } = useAuth();
  // Phase 28C: below 640px the links are behind a Menu button
  const [open, setOpen] = useState(false);
  const installApp = useInstallApp();

  const links =
    user?.role === "admin"
      ? [...LINKS, { href: "/admin", label: "Admin" }]
      : LINKS;

  return (
    <nav
      aria-label="Main"
      className={`flex flex-wrap items-center gap-2 ${
        open
          ? // On a phone the open menu lies over the page, so the page does not move
            "max-sm:fixed max-sm:inset-x-2 max-sm:top-2 max-sm:z-40 max-sm:max-h-[90dvh] max-sm:overflow-y-auto max-sm:rounded-xl max-sm:border max-sm:border-slate-700 max-sm:bg-slate-950 max-sm:p-3"
          : ""
      }`}
    >
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 sm:hidden"
      >
        {open ? "Close menu" : "Menu"}
      </button>
      {links.map((link) => {
        const active = pathname === link.href;
        return (
          <Link
            key={link.href}
            href={link.href}
            aria-current={active ? "page" : undefined}
            onClick={() => setOpen(false)}
            className={`rounded-lg border px-3 py-1 text-sm ${open ? "" : "hidden sm:inline"} ${
              active
                ? "border-indigo-500 bg-indigo-950 text-indigo-200"
                : "border-slate-700 hover:bg-slate-800"
            }`}
          >
            {link.label}
          </Link>
        );
      })}
      {installApp && (
        <button
          type="button"
          onClick={installApp}
          className="rounded-lg border border-indigo-500 bg-indigo-950 px-3 py-1 text-sm text-indigo-200 hover:bg-indigo-900"
        >
          Install app
        </button>
      )}
    </nav>
  );
}