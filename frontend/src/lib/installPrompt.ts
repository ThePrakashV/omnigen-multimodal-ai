"use client";

import { useSyncExternalStore } from "react";

// Phase 28C: the browser's "Install app" offer. It can fire before React has mounted,
// so it is caught when this file is loaded, not inside an effect.

interface InstallEvent extends Event {
  prompt: () => Promise<unknown>;
}

let installEvent: InstallEvent | null = null;
const listeners = new Set<() => void>();

function setInstallEvent(event: InstallEvent | null) {
  installEvent = event;
  listeners.forEach((listener) => listener());
}

if (typeof window !== "undefined") {
  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    setInstallEvent(event as InstallEvent);
  });
  window.addEventListener("appinstalled", () => setInstallEvent(null));
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

// A function that opens the install dialog, or null when there is nothing to offer
export function useInstallApp(): (() => void) | null {
  const event = useSyncExternalStore(
    subscribe,
    () => installEvent,
    () => null,
  );
  if (!event) return null;
  return () => {
    // One prompt per event
    setInstallEvent(null);
    void event.prompt();
  };
}