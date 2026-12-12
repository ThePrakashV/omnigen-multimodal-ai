"use client";

import { useCallback, useEffect, useState, type ReactNode } from "react";
import VoiceBiometrics from "@/components/security/VoiceBiometrics";
import { ApiError } from "@/lib/api";
import {
  decideApproval,
  deleteMyData,
  exportMyData,
  fetchAdminAudit,
  fetchAdminEvents,
  fetchApprovals,
  fetchAudit,
  fetchEvents,
  fetchSecurityStatus,
  type Approval,
  type AuditRow,
  type EventList,
  type SecurityEvent,
  type SecurityStatus,
} from "@/lib/securityApi";

const APPROVAL_REFRESH_MS = 3000; // an approval expires in 60 s by default
const PAGE = 20;

const button =
  "rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-40";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
      <h2 className="mb-3 text-sm font-semibold text-slate-200">{title}</h2>
      {children}
    </section>
  );
}

function Table({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  if (rows.length === 0) {
    return <p className="text-sm text-slate-400">Records illa.</p>;
  }
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="text-slate-400">
          <tr>
            {head.map((h) => (
              <th key={h} className="py-1 pr-3 font-medium">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-t border-slate-800">
              {row.map((cell, j) => (
                <td key={j} className="py-1 pr-3 align-top">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const when = (value: string) => {
  // the database may return UTC without a zone mark
  const hasZone = /(Z|[+-]\d\d:\d\d)$/.test(value);
  return new Date(hasZone ? value : `${value}Z`).toLocaleString();
};

const eventRow = (e: SecurityEvent) => [when(e.created_at), e.kind, e.action, e.detail];
const auditRow = (a: AuditRow) => [when(a.created_at), a.action, a.target, a.detail];

interface Props {
  token: string;
  isAdmin: boolean;
  onAuthExpired: () => void;
}

export default function SecurityPanel({ token, isAdmin, onAuthExpired }: Props) {
  const [status, setStatus] = useState<SecurityStatus | null>(null);
  const [approvals, setApprovals] = useState<Approval[]>([]);
  const [events, setEvents] = useState<EventList>({ items: [], total: 0 });
  const [audit, setAudit] = useState<AuditRow[]>([]);
  const [adminEvents, setAdminEvents] = useState<SecurityEvent[]>([]);
  const [adminAudit, setAdminAudit] = useState<AuditRow[]>([]);
  const [offset, setOffset] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  const refresh = useCallback(() => setRefreshKey((k) => k + 1), []);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Security data load aagala.");
    },
    [onAuthExpired],
  );

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetchSecurityStatus(token),
      fetchEvents(token, PAGE, offset),
      fetchAudit(token),
      isAdmin ? fetchAdminEvents(token) : null,
      isAdmin ? fetchAdminAudit(token) : null,
    ])
      .then(([st, ev, au, allEvents, allAudit]) => {
        if (cancelled) return;
        setStatus(st);
        setEvents(ev);
        setAudit(au.items);
        setAdminEvents(allEvents?.items ?? []);
        setAdminAudit(allAudit?.items ?? []);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!cancelled) fail(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, isAdmin, offset, refreshKey, fail]);

  // Pending approvals are polled: the agent is waiting for the answer.
  useEffect(() => {
    let cancelled = false;
    const load = () => {
      fetchApprovals(token)
        .then((list) => {
          if (!cancelled) setApprovals(list.items);
        })
        .catch((err: unknown) => {
          if (!cancelled) fail(err);
        });
    };
    load();
    const id = window.setInterval(load, APPROVAL_REFRESH_MS);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [token, refreshKey, fail]);

  async function decide(id: string, approve: boolean) {
    try {
      await decideApproval(token, id, approve);
    } catch (err) {
      fail(err);
    }
    refresh();
  }

  async function download() {
    try {
      const data = await exportMyData(token);
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
      );
      const link = document.createElement("a");
      link.href = url;
      link.download = "omnigen-security-data.json";
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      fail(err);
    }
  }

  async function erase() {
    setConfirmDelete(false);
    try {
      const counts = await deleteMyData(token);
      setNotice(
        `Deleted: ${counts.events} events, ${counts.consents} consents, ${counts.facts} facts, ${counts.tasks} tasks, ${counts.models} models, ${counts.workflows} workflows, ${counts.task_runs} task runs, ${counts.simulations} simulations, ${counts.workspaces} workspaces.`,
      );
      setOffset(0);
      refresh();
    } catch (err) {
      fail(err);
    }
  }

  const modeStyle =
    status?.mode === "block"
      ? "bg-emerald-900/60 text-emerald-300"
      : "bg-amber-900/60 text-amber-300";

  return (
    <div className="flex flex-col gap-4">
      {error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}

      <Section title="Security mode">
        {status ? (
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400">
            <span className={`rounded-full px-3 py-1 text-sm font-semibold ${modeStyle}`}>
              {status.mode}
            </span>
            <span>Max input: {status.max_total_chars} chars</span>
            <span>
              Chat limit: {status.chat_rate_max} per {status.chat_rate_window_seconds}s
            </span>
            <span>Approval timeout: {status.approval_timeout_seconds}s</span>
            <button className={button} onClick={refresh}>
              Refresh
            </button>
          </div>
        ) : (
          <p className="text-sm text-slate-400">Load aagudhu...</p>
        )}
        {status?.mode === "flag" && (
          <p className="mt-2 text-xs text-amber-300">
            flag mode: suspicious input log mattum aagum, block aagaadhu. Block panna .env-la
            SECURITY_MODE=block.
          </p>
        )}
      </Section>

      <Section title={`Pending approvals (${approvals.length})`}>
        {approvals.length === 0 ? (
          <p className="text-sm text-slate-400">Approve panna edhuvum illa.</p>
        ) : (
          <ul className="flex flex-col gap-2">
            {approvals.map((item) => (
              <li
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-900 p-3 text-sm"
              >
                <div>
                  <p className="font-medium">
                    {item.tool}{" "}
                    <span className="text-xs text-slate-400">{item.seconds_left}s left</span>
                  </p>
                  <p className="break-all text-xs text-slate-400">{item.preview}</p>
                </div>
                <div className="flex gap-2">
                  <button className={button} onClick={() => void decide(item.id, true)}>
                    Approve
                  </button>
                  <button className={button} onClick={() => void decide(item.id, false)}>
                    Deny
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Section>

      <Section title={`My security events (${events.total})`}>
        <Table head={["Time", "Kind", "Action", "Detail"]} rows={events.items.map(eventRow)} />
        <div className="mt-2 flex gap-2">
          <button
            className={button}
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - PAGE))}
          >
            Newer
          </button>
          <button
            className={button}
            disabled={offset + PAGE >= events.total}
            onClick={() => setOffset(offset + PAGE)}
          >
            Older
          </button>
        </div>
      </Section>

      <Section title="My audit history">
        <Table head={["Time", "Action", "Target", "Detail"]} rows={audit.map(auditRow)} />
      </Section>

      <VoiceBiometrics
        token={token}
        onAuthExpired={onAuthExpired}
        refreshKey={refreshKey}
        onChanged={refresh}
      />

      <Section title="Privacy">
        <p className="mb-3 text-xs text-slate-400">
          Events, consents, voiceprint, knowledge graph facts, tasks, registered models, workflows, task runs, simulations, workspaces (neenga owner-a irukkiradhu ellaa members-kum delete aagum).
          Delete pannaalum audit history, memories, documents, DL Studio exports irukkum.
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <button className={button} onClick={() => void download()}>
            Export my data (JSON)
          </button>
          {confirmDelete ? (
            <>
              <button
                className="rounded-lg border border-red-800 bg-red-950 px-3 py-1 text-sm text-red-300"
                onClick={() => void erase()}
              >
                Confirm delete
              </button>
              <button className={button} onClick={() => setConfirmDelete(false)}>
                Cancel
              </button>
            </>
          ) : (
            <button className={button} onClick={() => setConfirmDelete(true)}>
              Delete my data
            </button>
          )}
          {notice && <span className="text-xs text-emerald-300">{notice}</span>}
        </div>
      </Section>

      {isAdmin && (
        <>
          <Section title="Admin: all users' events (latest 50)">
            <Table
              head={["Time", "User", "Kind", "Action", "Detail"]}
              rows={adminEvents.map((e) => [
                when(e.created_at),
                e.user_id ?? "-",
                e.kind,
                e.action,
                e.detail,
              ])}
            />
          </Section>
          <Section title="Admin: all users' audit (latest 50)">
            <Table
              head={["Time", "User", "Action", "Target", "Detail"]}
              rows={adminAudit.map((a) => [
                when(a.created_at),
                a.user_id ?? "-",
                a.action,
                a.target,
                a.detail,
              ])}
            />
          </Section>
        </>
      )}
    </div>
  );
}