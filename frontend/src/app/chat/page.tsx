"use client";

import { useRouter } from "next/navigation";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import AppNav from "@/components/AppNav";
import DocumentsPanel from "@/components/DocumentsPanel";
import MemoryPanel from "@/components/MemoryPanel";
import { useAuth } from "@/context/AuthContext";
import { fetchProviders } from "@/lib/api";
import { useChatSocket } from "@/hooks/useChatSocket";
import { useSpeech } from "@/hooks/useSpeech";
import { loadTtsSettings } from "@/lib/ttsSettings";
import type {
  ChatMessage,
  ConnectionStatus,
  DocStatusFrame,
  DocumentInfo,
  ProviderStatus,
  ProvidersResponse,
} from "@/lib/types";

const STATUS_BADGE: Record<ConnectionStatus, { label: string; cls: string }> = {
  connecting: { label: "Connecting...", cls: "bg-amber-950 text-amber-300" },
  open: { label: "Connected", cls: "bg-emerald-950 text-emerald-300" },
  reconnecting: { label: "Reconnecting...", cls: "bg-amber-950 text-amber-300" },
  replaced: { label: "Replaced", cls: "bg-red-950 text-red-300" },
};

function providerLabel(p: ProviderStatus): string {
  if (!p.enabled) return `${p.name} (not enabled)`;
  if (p.reachable === false) return `${p.name} (not reachable)`;
  return p.name;
}

export default function ChatPage() {
  const { token, user, ready, logout } = useAuth();
  const router = useRouter();

  const [providers, setProviders] = useState<ProvidersResponse | null>(null);
  const [providersError, setProvidersError] = useState<string | null>(null);
  const [providersRefreshKey, setProvidersRefreshKey] = useState(0);
  const [selectedProvider, setSelectedProvider] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);

  // Phase 6: documents and RAG
  const [useRag, setUseRag] = useState(false);
  const [readyDocs, setReadyDocs] = useState(0);
  const [docProgress, setDocProgress] = useState<Record<string, DocStatusFrame>>(
    {},
  );
  const [docsRefreshKey, setDocsRefreshKey] = useState(0);

  // Phase 7: long-term memory
  const [useMemory, setUseMemory] = useState(false);
  const [memoryCount, setMemoryCount] = useState(0);

  // Phase 18: read an answer aloud
  const [speakingId, setSpeakingId] = useState<string | null>(null);

  const handleAuthExpired = useCallback(() => {
    logout();
    router.replace("/login");
  }, [logout, router]);

  const speech = useSpeech({ token, onAuthExpired: handleAuthExpired });
  // Only the message that was clicked shows Stop, and only while sound is loading or playing
  const activeSpeakId = speech.state === "idle" ? null : speakingId;

  // Called from the WebSocket for every doc_status frame (an event, not an effect).
  const handleDocStatus = useCallback((frame: DocStatusFrame) => {
    setDocProgress((prev) => ({ ...prev, [frame.doc_id]: frame }));
    if (frame.status !== "processing") {
      setDocsRefreshKey((k) => k + 1);
    }
  }, []);

  const handleDocsLoaded = useCallback((docs: DocumentInfo[]) => {
    setReadyDocs(docs.filter((d) => d.status === "ready").length);
  }, []);

  const handleMemoriesLoaded = useCallback((count: number) => {
    setMemoryCount(count);
  }, []);

  const chat = useChatSocket({
    token,
    onAuthExpired: handleAuthExpired,
    onDocStatus: handleDocStatus,
  });
  const { status, messages, streaming, error } = chat;

  const provider = selectedProvider ?? providers?.default ?? "";
  const ragActive = useRag && readyDocs > 0;
  // The backend uses saved memories only in normal chat. Approved graph facts are used
  // in both normal and document (RAG) mode, so the flag is always sent when ticked.
  const memoryActive = useMemory;

  // Not logged in -> go to login.
  useEffect(() => {
    if (ready && !token) {
      router.replace("/login");
    }
  }, [ready, token, router]);

  // Load provider status. setState happens only inside promise callbacks.
  // The Refresh button changes providersRefreshKey, which re-runs this effect.
  useEffect(() => {
    if (!token) return;
    let cancelled = false;

    fetchProviders(token)
      .then((data) => {
        if (cancelled) return;
        setProviders(data);
        setProvidersError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setProvidersError(
          err instanceof Error ? err.message : "Providers load aagala",
        );
      });

    return () => {
      cancelled = true;
    };
  }, [token, providersRefreshKey]);

  // Keep the newest tokens in view.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function submit() {
    if (!input.trim() || streaming || status !== "open") return;
    if (chat.send(input, provider || undefined, ragActive, memoryActive)) {
      setInput("");
    }
  }

  function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    submit();
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter sends, Shift+Enter adds a new line.
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  }

  // Voice, speed and volume come from the Voice page (stored in this browser)
  function speakMessage(m: ChatMessage) {
    if (activeSpeakId === m.id) {
      speech.stop();
      return;
    }
    const settings = loadTtsSettings();
    setSpeakingId(m.id);
    void speech.speak({
      text: m.content,
      voice: settings.voice || undefined,
      speed: settings.speed,
      volume: settings.volume,
    });
  }

  function onClear() {
    speech.stop();
    chat.clear();
  }

  if (!ready || !token) {
    return (
      <main className="flex min-h-screen items-center justify-center text-slate-400">
        Loading...
      </main>
    );
  }

  const badge = STATUS_BADGE[status];
  const lastIndex = messages.length - 1;

  return (
    <main className="mx-auto flex h-dvh max-w-5xl flex-col gap-3 p-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold">OmniGen Chat</h1>
          <p className="text-xs text-slate-400">
            {user?.email} ({user?.role})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className={`rounded-full px-3 py-1 text-xs ${badge.cls}`}>
            {badge.label}
          </span>

          <select
            aria-label="LLM provider"
            value={provider}
            onChange={(e) => setSelectedProvider(e.target.value)}
            disabled={streaming || !providers}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm"
          >
            {providers?.providers.map((p) => (
              <option key={p.name} value={p.name} disabled={!p.enabled}>
                {providerLabel(p)}
              </option>
            ))}
          </select>

          <AppNav />
          <button
            onClick={() => setProvidersRefreshKey((k) => k + 1)}
            className="rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800"
          >
            Refresh
          </button>
          <button
            onClick={onClear}
            disabled={streaming || messages.length === 0}
            className="rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-40"
          >
            Clear
          </button>
          <button
            onClick={handleAuthExpired}
            className="rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800"
          >
            Logout
          </button>
        </div>
      </header>

      {providersError && (
        <p className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {providersError}
        </p>
      )}

      {status === "replaced" && (
        <div className="flex items-center justify-between rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          <span>
            Vera tab-la OmniGen open aagi indha connection replace aagiduchu.
          </span>
          <button
            onClick={chat.reconnect}
            className="rounded-lg bg-red-800 px-3 py-1 text-white hover:bg-red-700"
          >
            Reconnect
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1 flex-col gap-3 md:flex-row">
        {/* Chat column */}
        <div className="flex min-h-0 flex-1 flex-col gap-3">
          <section
            aria-live="polite"
            className="flex-1 space-y-3 overflow-y-auto rounded-2xl border border-slate-800 bg-slate-900/40 p-4"
          >
            {messages.length === 0 && (
              <p className="text-center text-sm text-slate-500">
                Edhavadhu type panni Enter press pannu. Shift+Enter = new line.
              </p>
            )}

            {messages.map((m, i) => {
              const isUser = m.role === "user";
              const showCursor = streaming && i === lastIndex && !isUser;
              const isSpeaking = activeSpeakId === m.id;
              return (
                <div
                  key={m.id}
                  className={`flex ${isUser ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`max-w-[85%] break-words rounded-2xl px-4 py-2 text-sm ${
                      isUser ? "bg-indigo-600" : "bg-slate-800"
                    }`}
                  >
                    {m.cached && (
                      <span className="mb-1 inline-block rounded-full bg-slate-700 px-2 py-0.5 text-xs text-slate-300">
                        cached
                      </span>
                    )}

                    <div className="whitespace-pre-wrap">
                      {m.content}
                      {showCursor && <span className="animate-pulse">▍</span>}
                    </div>

                    {!isUser && m.content && !showCursor && (
                      <div className="mt-2 flex justify-end">
                        <button
                          type="button"
                          onClick={() => speakMessage(m)}
                          aria-label={
                            isSpeaking ? "Stop speaking" : "Read this answer aloud"
                          }
                          className="rounded-lg border border-slate-600 px-2 py-0.5 text-xs text-slate-300 hover:bg-slate-700"
                        >
                          {isSpeaking
                            ? speech.state === "loading"
                              ? "Loading... (Stop)"
                              : "Stop"
                            : "Speak"}
                        </button>
                      </div>
                    )}

                    {m.memories && m.memories.length > 0 && (
                      <details className="mt-2 border-t border-slate-700 pt-2 text-xs text-slate-300">
                        <summary className="cursor-pointer text-slate-400">
                          Memories used ({m.memories.length})
                        </summary>
                        <ul className="mt-1 space-y-1">
                          {m.memories.map((mem) => (
                            <li key={mem.id}>
                              <span className="text-slate-400">{mem.content}</span>{" "}
                              <span className="text-slate-500">
                                (score {mem.score.toFixed(2)})
                              </span>
                            </li>
                          ))}
                        </ul>
                      </details>
                    )}

                    {m.facts && m.facts.length > 0 && (
                      <details className="mt-2 border-t border-slate-700 pt-2 text-xs text-slate-300">
                        <summary className="cursor-pointer text-slate-400">
                          Facts used ({m.facts.length})
                        </summary>
                        <ul className="mt-1 space-y-1">
                          {m.facts.map((fact) => (
                            <li key={fact.id} className="text-slate-400">
                              {fact.text}
                            </li>
                          ))}
                        </ul>
                      </details>
                    )}

                    {m.sources && m.sources.length > 0 && (
                      <details className="mt-2 border-t border-slate-700 pt-2 text-xs text-slate-300">
                        <summary className="cursor-pointer text-slate-400">
                          Sources ({m.sources.length})
                        </summary>
                        <ol className="mt-1 space-y-2">
                          {m.sources.map((s, n) => (
                            <li key={`${s.doc_id}-${n}`}>
                              <p className="font-medium">
                                [{n + 1}] {s.filename}
                                {s.page ? `, page ${s.page}` : ""}{" "}
                                <span className="text-slate-500">
                                  (score {s.score.toFixed(2)})
                                </span>
                              </p>
                              <p className="text-slate-400">{s.snippet}</p>
                            </li>
                          ))}
                        </ol>
                      </details>
                    )}
                  </div>
                </div>
              );
            })}
            <div ref={bottomRef} />
          </section>

          {error && (
            <p
              role="alert"
              className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300"
            >
              {error}
            </p>
          )}

          {speech.error && (
            <p
              role="alert"
              className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300"
            >
              Speak: {speech.error}
            </p>
          )}

          <div className="flex flex-wrap gap-x-6 gap-y-1">
            <label className="flex items-center gap-2 text-sm text-slate-300">
              <input
                type="checkbox"
                checked={useRag}
                onChange={(e) => setUseRag(e.target.checked)}
                disabled={streaming || readyDocs === 0}
              />
              <span>
                Documents-la irundhu answer (RAG)
                {readyDocs === 0 && (
                  <span className="text-slate-500"> · ready document illa</span>
                )}
              </span>
            </label>

            <label className="flex items-center gap-2 text-sm text-slate-300">
              <input
                type="checkbox"
                checked={useMemory}
                onChange={(e) => setUseMemory(e.target.checked)}
                disabled={streaming}
              />
              <span>
                Memory + approved facts use pannu
                {memoryCount === 0 && (
                  <span className="text-slate-500"> · memory illa</span>
                )}
                {ragActive && (
                  <span className="text-slate-500"> · RAG on-la facts mattum</span>
                )}
              </span>
            </label>
          </div>

          <form onSubmit={onSubmit} className="flex items-end gap-2">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKeyDown}
              rows={2}
              maxLength={8000}
              placeholder="Message type pannu..."
              className="flex-1 resize-none rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-indigo-500"
            />
            {streaming ? (
              <button
                type="button"
                onClick={chat.cancel}
                className="rounded-lg bg-red-700 px-4 py-2 text-sm font-medium hover:bg-red-600"
              >
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={status !== "open" || !input.trim()}
                className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
              >
                Send
              </button>
            )}
          </form>
        </div>

        {/* Side column: documents and memories */}
        <aside className="flex max-h-64 shrink-0 flex-col gap-3 overflow-y-auto md:max-h-none md:w-72">
          <DocumentsPanel
            token={token}
            progress={docProgress}
            refreshKey={docsRefreshKey}
            onLoaded={handleDocsLoaded}
          />
          <MemoryPanel token={token} onLoaded={handleMemoriesLoaded} />
        </aside>
      </div>
    </main>
  );
}