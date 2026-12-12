"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAuth } from "@/context/AuthContext";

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

  const links =
    user?.role === "admin"
      ? [...LINKS, { href: "/admin", label: "Admin" }]
      : LINKS;

  return (
    <nav aria-label="Main" className="flex flex-wrap items-center gap-2">
      {links.map((link) => {
        const active = pathname === link.href;
        return (
          <Link
            key={link.href}
            href={link.href}
            aria-current={active ? "page" : undefined}
            className={`rounded-lg border px-3 py-1 text-sm ${
              active
                ? "border-indigo-500 bg-indigo-950 text-indigo-200"
                : "border-slate-700 hover:bg-slate-800"
            }`}
          >
            {link.label}
          </Link>
        );
      })}
    </nav>
  );
}