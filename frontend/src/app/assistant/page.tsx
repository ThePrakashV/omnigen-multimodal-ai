"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import AppNav from "@/components/AppNav";
import TaskPanel from "@/components/TaskPanel";
import { button, field } from "@/components/knowledge/ui";
import { useAuth } from "@/context/AuthContext";
import { useChatSocket } from "@/hooks/useChatSocket";
import { useSpeech } from "@/hooks/useSpeech";
import { useTasks } from "@/hooks/useTasks";
import { useVoiceControl } from "@/hooks/useVoiceControl";
import { ApiError } from "@/lib/api";
import { sendCommand, type AssistantTask } from "@/lib/assistantApi";
import type { VoicePhase } from "@/lib/voiceTypes";

const BRIEF_COMMAND = "daily brief";

interface Exchange {
  id: number;
  text: string;
  reply: string;
}

const PHASE_TEXT: Record<VoicePhase, string> = {
  idle: 'Waiting for "Hey OmniGen"',
  hearing: "Pesaradhu kekkudhu...",
  processing: "Whisper check pannudhu...",
  armed: "Ready: ippo unga command sollunga",
};

export default function AssistantPage() {
  const { token, user, ready, logout } = useAuth();
  const router = useRouter();

  const handleAuthExpired = useCallback(() => {
    logout();
    router.replace("/login");
  }, [logout, router]);

  const {
    messages,
    streaming,
    status: chatStatus,
    error: chatError,
    send,
  } = useChatSocket({ token, onAuthExpired: handleAuthExpired });
  const {
    state: speechState,
    error: speechError,
    speak,
    stop: stopSpeech,
  } = useSpeech({ token, onAuthExpired: handleAuthExpired });

  const [notice, setNotice] = useState<string | null>(null);
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const [typed, setTyped] = useState("");
  const exchangeIdRef = useRef(0);
  // true while an answer to a spoken command is on its way: it is read aloud
  const pendingSpeakRef = useRef(false);
  const prevStreamingRef = useRef(false);
  const speechStateRef = useRef(speechState);
  const messagesRef = useRef(messages);

  useEffect(() => {
    speechStateRef.current = speechState;
    messagesRef.current = messages;
  });

  const announce = useCallback(
    (due: AssistantTask[]) => {
      void speak({ text: due.map((t) => `Reminder: ${t.title}.`).join(" ").slice(0, 1000) });
    },
    [speak],
  );
  const {
    tasks,
    alerts,
    error: taskError,
    reload,
    dismiss,
    add,
    setDone,
    remove,
  } = useTasks({ token, onAuthExpired: handleAuthExpired, onDue: announce });

  // A spoken or typed sentence: task commands are answered by the server without the
  // LLM, everything else goes to the normal chat (with saved memories).
  const handleCommand = useCallback(
    async (text: string) => {
      if (!token) return;
      setNotice(null);
      try {
        const result = await sendCommand(token, text.slice(0, 500));
        if (result.handled) {
          pendingSpeakRef.current = false;
          exchangeIdRef.current += 1;
          const entry = { id: exchangeIdRef.current, text, reply: result.reply };
          setExchanges((prev) => [...prev, entry].slice(-5));
          void speak({ text: result.reply.slice(0, 1000) });
          void reload();
          return;
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          handleAuthExpired();
          return;
        }
        // Not sent to the chat: it may have been a task command
        setNotice(err instanceof Error ? err.message : "Command anuppa mudiyala.");
        return;
      }
      if (send(text, undefined, false, true)) {
        pendingSpeakRef.current = true;
      } else {
        setNotice("Command anuppa mudiyala (chat busy illa connection illa).");
      }
    },
    [token, send, speak, reload, handleAuthExpired],
  );

  function submitTyped(event: FormEvent) {
    event.preventDefault();
    const text = typed.trim();
    if (!text) return;
    setTyped("");
    void handleCommand(text);
  }

  // Barge-in: the user starts to speak while OmniGen is talking -> stop the sound.
  const handleSpeechStart = useCallback(() => {
    if (speechStateRef.current !== "idle") stopSpeech();
  }, [stopSpeech]);

  const voice = useVoiceControl({
    token,
    onAuthExpired: handleAuthExpired,
    onCommand: handleCommand,
    onSpeechStart: handleSpeechStart,
  });

  // The answer to a spoken command finished -> read it aloud.
  useEffect(() => {
    const wasStreaming = prevStreamingRef.current;
    prevStreamingRef.current = streaming;
    if (!wasStreaming || streaming || !pendingSpeakRef.current) return;
    pendingSpeakRef.current = false;
    const last = [...messagesRef.current]
      .reverse()
      .find((m) => m.role === "assistant" && m.content.trim() !== "");
    if (!last) return;
    const timer = setTimeout(() => {
      void speak({ text: last.content });
    }, 0);
    return () => clearTimeout(timer);
  }, [streaming, speak]);

  // Not logged in -> go to login.
  useEffect(() => {
    if (ready && !token) {
      router.replace("/login");
    }
  }, [ready, token, router]);

  if (!ready || !token) {
    return (
      <main className="flex min-h-screen items-center justify-center text-slate-400">
        Loading...
      </main>
    );
  }

  const listening = voice.state === "listening";
  const errors = [voice.error, chatError, speechError, taskError, notice].filter(
    (item): item is string => Boolean(item),
  );

  return (
    <main className="mx-auto flex min-h-dvh max-w-3xl flex-col gap-4 p-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold">OmniGen Assistant</h1>
          <p className="text-xs text-slate-400">
            {user?.email} ({user?.role})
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

      <section className="flex flex-col gap-3 rounded-xl border border-slate-700 p-4">
        <div className="flex flex-wrap items-center gap-3">
          {listening ? (
            <button
              onClick={voice.stop}
              className="rounded-lg border border-red-500 bg-red-950 px-4 py-2 text-sm text-red-200 hover:bg-red-900"
            >
              Stop listening
            </button>
          ) : (
            <button
              onClick={() => void voice.start()}
              disabled={voice.state === "starting"}
              className="rounded-lg border border-indigo-500 bg-indigo-950 px-4 py-2 text-sm text-indigo-200 hover:bg-indigo-900 disabled:opacity-50"
            >
              {voice.state === "starting" ? "Starting..." : "Start listening"}
            </button>
          )}
          <span className="text-sm text-slate-300">
            {listening ? PHASE_TEXT[voice.phase] : "Mic off"}
          </span>
        </div>

        <p className="text-xs text-slate-400">
          Mic: {voice.state} | Chat socket: {chatStatus} | Speaking: {speechState}
          {streaming ? " | Thinking..." : ""}
        </p>
        <p className="text-xs text-slate-500">
          &quot;Hey OmniGen&quot; nu sollitu konjam pause pannunga, apram command.
          Ore sentence-lum sollalaam: &quot;Hey OmniGen, what is two plus two&quot;.
          OmniGen pesumbodhu nee pesinaa adhu niruthidum. Headphones best (speaker
          echo-vaala thaana trigger aagalaam). Mic http://localhost:3000 la mattum
          work aagum.
        </p>
        {voice.lastHeard && (
          <p className="text-sm text-slate-300">Last command: {voice.lastHeard}</p>
        )}
      </section>

      {alerts.map((task) => (
        <div
          key={task.id}
          role="alert"
          className="flex flex-wrap items-center gap-2 rounded-lg border border-indigo-500 bg-indigo-950 p-3 text-sm"
        >
          <span className="min-w-0 flex-1 break-words">Reminder: {task.title}</span>
          <button className={button} onClick={() => void setDone(task.id, true)}>
            Done
          </button>
          <button className={button} onClick={() => dismiss(task.id)}>
            Close
          </button>
        </div>
      ))}

      <form onSubmit={submitTyped} className="flex flex-wrap gap-2">
        <input
          value={typed}
          onChange={(e) => setTyped(e.target.value)}
          maxLength={500}
          placeholder="Type: remind me in 10 minutes to drink water"
          aria-label="Command"
          className={`${field} min-w-0 flex-1`}
        />
        <button type="submit" className={button} disabled={!typed.trim()}>
          Send
        </button>
        <button type="button" className={button} onClick={() => void handleCommand(BRIEF_COMMAND)}>
          Daily brief
        </button>
      </form>

      {errors.length > 0 && (
        <div className="flex flex-col gap-1 rounded-lg border border-amber-700 bg-amber-950 p-3 text-sm text-amber-200">
          {errors.map((item) => (
            <p key={item}>{item}</p>
          ))}
        </div>
      )}

      {exchanges.length > 0 && (
        <section aria-label="Task replies" className="flex flex-col gap-2">
          {exchanges.map((item) => (
            <div key={item.id} className="rounded-xl border border-slate-800 px-3 py-2 text-sm">
              <p className="text-slate-400">{item.text}</p>
              <p>{item.reply}</p>
            </div>
          ))}
        </section>
      )}

      <TaskPanel
        tasks={tasks}
        onAdd={add}
        onDone={(taskId, done) => void setDone(taskId, done)}
        onDelete={(taskId) => void remove(taskId)}
      />

      <section className="flex flex-col gap-2">
        {messages.slice(-8).map((m) => (
          <div
            key={m.id}
            className={`max-w-[85%] whitespace-pre-wrap rounded-xl px-3 py-2 text-sm ${
              m.role === "user"
                ? "self-end bg-indigo-900 text-indigo-100"
                : "self-start bg-slate-800 text-slate-100"
            }`}
          >
            {m.content || "..."}
          </div>
        ))}
      </section>
    </main>
  );
}