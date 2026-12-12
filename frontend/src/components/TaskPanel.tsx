"use client";

import { useState, type FormEvent } from "react";
import { Section, button, field } from "@/components/knowledge/ui";
import type { AssistantTask } from "@/lib/assistantApi";

interface Props {
  tasks: AssistantTask[];
  onAdd: (title: string, dueAt: string | null) => Promise<boolean>;
  onDone: (taskId: number, done: boolean) => void;
  onDelete: (taskId: number) => void;
}

export default function TaskPanel({ tasks, onAdd, onDone, onDelete }: Props) {
  const [title, setTitle] = useState("");
  const [due, setDue] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!title.trim()) return;
    // datetime-local is the user's local time; send it as UTC
    const dueAt = due ? new Date(due).toISOString() : null;
    if (await onAdd(title.trim(), dueAt)) {
      setTitle("");
      setDue("");
    }
  }

  const open = tasks.filter((t) => !t.done).length;

  return (
    <Section title={`Tasks (${open} open)`}>
      <form onSubmit={(e) => void submit(e)} className="mb-3 flex flex-wrap gap-2">
        <input
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          maxLength={200}
          placeholder="Pudhu task"
          aria-label="Task title"
          className={`${field} min-w-0 flex-1`}
        />
        <input
          type="datetime-local"
          value={due}
          onChange={(e) => setDue(e.target.value)}
          aria-label="Reminder time (optional)"
          className={field}
        />
        <button type="submit" className={button} disabled={!title.trim()}>
          Add
        </button>
      </form>

      {tasks.length === 0 && <p className="text-xs text-slate-400">Tasks illa.</p>}
      <ul className="flex flex-col gap-1">
        {tasks.map((task) => (
          <li key={task.id} className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={task.done}
              onChange={(e) => onDone(task.id, e.target.checked)}
              aria-label={`Done: ${task.title}`}
            />
            <span
              className={`min-w-0 flex-1 break-words ${task.done ? "text-slate-500 line-through" : ""}`}
            >
              <span className="text-slate-500">#{task.id}</span> {task.title}
              {task.due_at && (
                <span className="text-xs text-slate-400">
                  {" "}
                  · {new Date(task.due_at).toLocaleString()}
                  {task.notified && !task.done ? " (reminded)" : ""}
                </span>
              )}
            </span>
            <button
              className={button}
              onClick={() => onDelete(task.id)}
              aria-label={`Delete: ${task.title}`}
            >
              Delete
            </button>
          </li>
        ))}
      </ul>
    </Section>
  );
}