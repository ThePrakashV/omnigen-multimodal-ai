"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import {
  createTask,
  deleteTask,
  fetchDueReminders,
  fetchTasks,
  setTaskDone,
  type AssistantTask,
} from "@/lib/assistantApi";

const POLL_MS = 10_000;

interface Options {
  token: string | null;
  onAuthExpired: () => void;
  // Called once for reminders that just became due
  onDue: (tasks: AssistantTask[]) => void;
}

// Task list of the user and the reminder check (only while this page is open)
export function useTasks({ token, onAuthExpired, onDue }: Options) {
  const [tasks, setTasks] = useState<AssistantTask[]>([]);
  const [alerts, setAlerts] = useState<AssistantTask[]>([]);
  const [error, setError] = useState<string | null>(null);
  const onDueRef = useRef(onDue);
  const onAuthExpiredRef = useRef(onAuthExpired);

  useEffect(() => {
    onDueRef.current = onDue;
    onAuthExpiredRef.current = onAuthExpired;
  });

  const fail = useCallback((err: unknown) => {
    if (err instanceof ApiError && err.status === 401) {
      onAuthExpiredRef.current();
      return;
    }
    setError(err instanceof Error ? err.message : "Task action aagala");
  }, []);

  const reload = useCallback(async () => {
    if (!token) return;
    try {
      setTasks(await fetchTasks(token));
    } catch (err) {
      fail(err);
    }
  }, [token, fail]);

  useEffect(() => {
    if (!token) return;
    const current = token;
    let cancelled = false;
    let checking = false;

    async function check() {
      if (checking) return;
      checking = true;
      try {
        const due = await fetchDueReminders(current);
        // Not dropped when cancelled: the server hands out each reminder only once
        if (due.length > 0) {
          setAlerts((prev) => [...prev, ...due]);
          onDueRef.current(due);
        }
        const list = await fetchTasks(current);
        if (!cancelled) {
          setTasks(list);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) fail(err);
      } finally {
        checking = false;
      }
    }

    // Small delay so that a double mount (React dev mode) does not claim twice
    const first = window.setTimeout(() => void check(), 300);
    const timer = window.setInterval(() => void check(), POLL_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(first);
      window.clearInterval(timer);
    };
  }, [token, fail]);

  const change = useCallback(
    async (work: (token: string) => Promise<unknown>): Promise<boolean> => {
      if (!token) return false;
      setError(null);
      try {
        await work(token);
        await reload();
        return true;
      } catch (err) {
        fail(err);
        return false;
      }
    },
    [token, reload, fail],
  );

  const dismiss = useCallback((taskId: number) => {
    setAlerts((prev) => prev.filter((t) => t.id !== taskId));
  }, []);

  return {
    tasks,
    alerts,
    error,
    reload,
    dismiss,
    add: (title: string, dueAt: string | null) => change((t) => createTask(t, title, dueAt)),
    setDone: (taskId: number, done: boolean) => {
      if (done) dismiss(taskId);
      return change((t) => setTaskDone(t, taskId, done));
    },
    remove: (taskId: number) => {
      dismiss(taskId);
      return change((t) => deleteTask(t, taskId));
    },
  };
}