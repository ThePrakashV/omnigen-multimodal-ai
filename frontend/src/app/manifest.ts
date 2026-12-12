import type { MetadataRoute } from "next";

// Phase 28A: makes OmniGen installable (served as /manifest.webmanifest)
export default function manifest(): MetadataRoute.Manifest {
  return {
    id: "/",
    name: "OmniGen",
    short_name: "OmniGen",
    description: "Local-first multimodal AI platform",
    start_url: "/",
    scope: "/",
    display: "standalone",
    background_color: "#020617",
    theme_color: "#020617",
    icons: [{ src: "/icon.svg", sizes: "any", type: "image/svg+xml", purpose: "any" }],
    shortcuts: [
      { name: "Chat", url: "/chat" },
      { name: "Assistant", url: "/assistant" },
    ],
  };
}