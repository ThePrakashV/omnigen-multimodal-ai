import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import "./globals.css";
import PwaBar from "@/components/PwaBar";
import { AuthProvider } from "@/context/AuthContext";

export const metadata: Metadata = {
  title: "OmniGen",
  description: "Next-Gen Multimodal AI Studio",
};

export const viewport: Viewport = {
  themeColor: "#020617",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased">
        <AuthProvider>{children}</AuthProvider>
        <PwaBar />
      </body>
    </html>
  );
}