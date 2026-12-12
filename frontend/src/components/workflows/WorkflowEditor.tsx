"use client";

import {
  addEdge,
  Background,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Connection,
  type Edge,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { button, field, Section } from "@/components/knowledge/ui";
import FlowNode, { KIND_NAMES, type FlowNodeType } from "@/components/workflows/FlowNode";
import NodeSettings from "@/components/workflows/NodeSettings";
import RunPanel from "@/components/workflows/RunPanel";
import { useAgentEvents } from "@/hooks/useAgentEvents";
import { ApiError } from "@/lib/api";
import * as api from "@/lib/workflowApi";

const nodeTypes = { step: FlowNode };
const DRAG_TYPE = "application/omnigen-node";
const KINDS = Object.keys(KIND_NAMES) as api.NodeType[];

function startConfig(kind: api.NodeType, number: number): Record<string, api.ConfigValue> {
  if (kind === "input" || kind === "output") return { name: `${kind}${number}` };
  if (kind === "template") return { template: "{{input}}" };
  if (kind === "condition") return { operator: "contains", value: "yes" };
  if (kind === "llm" || kind === "agent") return { prompt: "{{input}}" };
  return {};
}

function toFlow(spec: api.WorkflowSpec): { nodes: FlowNodeType[]; edges: Edge[] } {
  return {
    nodes: spec.nodes.map((n) => ({
      id: n.id,
      type: "step",
      position: { ...n.position },
      data: { kind: n.type, label: n.label, config: { ...n.config } },
    })),
    edges: spec.edges.map((e) => ({
      id: `${e.source}-${e.port}-${e.target}`,
      source: e.source,
      target: e.target,
      sourceHandle: e.port,
    })),
  };
}

function toSpec(nodes: FlowNodeType[], edges: Edge[]): api.WorkflowSpec {
  return {
    nodes: nodes.map((n) => ({
      id: n.id,
      type: n.data.kind,
      label: n.data.label,
      position: { x: Math.round(n.position.x), y: Math.round(n.position.y) },
      config: n.data.config,
    })),
    edges: edges.map((e) => ({
      source: e.source,
      target: e.target,
      port: (e.sourceHandle ?? "out") as api.Port,
    })),
  };
}

interface Props {
  token: string;
  onAuthExpired: () => void;
}

function Editor({ token, onAuthExpired }: Props) {
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNodeType>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [catalog, setCatalog] = useState<api.Catalog | null>(null);
  const [saved, setSaved] = useState<api.SavedWorkflow[]>([]);
  const [currentId, setCurrentId] = useState<number | null>(null);
  const [name, setName] = useState("My workflow");
  const [values, setValues] = useState<Record<string, string>>({});
  const [problems, setProblems] = useState<api.Problem[]>([]);
  const [run, setRun] = useState<api.Run | null>(null);
  const [history, setHistory] = useState<api.Run[]>([]);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const { screenToFlowPosition, fitView } = useReactFlow();
  const runIdRef = useRef<string | null>(null);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      if (err instanceof ApiError && Array.isArray(err.details)) {
        setProblems(err.details as api.Problem[]);
      }
      setMessage(err instanceof Error ? err.message : "Something went wrong");
    },
    [onAuthExpired],
  );

  useEffect(() => {
    let cancelled = false;
    Promise.all([api.fetchCatalog(token), api.fetchWorkflows(token), api.fetchRuns(token)])
      .then(([c, w, r]) => {
        if (cancelled) return;
        setCatalog(c);
        setSaved(w);
        setHistory(r);
      })
      .catch((err) => {
        if (!cancelled) fail(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, fail]);

  const refreshRun = useCallback(
    async (id: string) => {
      try {
        const latest = await api.fetchRun(token, id);
        if (runIdRef.current !== id) return;
        setRun(latest);
        if (latest.status !== "running") setHistory(await api.fetchRuns(token));
      } catch (err) {
        fail(err);
      }
    },
    [token, fail],
  );

  // Live status over the WebSocket; the timer below covers a dropped connection
  useAgentEvents({
    token,
    onAuthExpired,
    frameType: "workflow_status",
    onEvent: (frame) => {
      if (frame.run_id === runIdRef.current) void refreshRun(frame.run_id);
    },
  });

  const runningId = run?.status === "running" ? run.id : null;
  useEffect(() => {
    if (!runningId) return;
    const timer = setInterval(() => void refreshRun(runningId), 2500);
    return () => clearInterval(timer);
  }, [runningId, refreshRun]);

  function load(spec: api.WorkflowSpec, newName: string, id: number | null) {
    const flow = toFlow(spec);
    setNodes(flow.nodes);
    setEdges(flow.edges);
    setName(newName);
    setCurrentId(id);
    setProblems([]);
    setValues({});
    setRun(null);
    runIdRef.current = null;
    setMessage("");
    setTimeout(() => void fitView({ padding: 0.2 }), 50);
  }

  function addNode(kind: api.NodeType, position?: { x: number; y: number }) {
    if (catalog && nodes.length >= catalog.max_nodes) {
      setMessage(`Max ${catalog.max_nodes} nodes`);
      return;
    }
    let number = 1;
    while (nodes.some((n) => n.id === `${kind}_${number}`)) number += 1;
    setNodes((all) => [
      ...all.map((n) => ({ ...n, selected: false })),
      {
        id: `${kind}_${number}`,
        type: "step",
        selected: true,
        position: position ?? { x: 40 + (all.length % 4) * 220, y: 40 + Math.floor(all.length / 4) * 110 },
        data: { kind, label: "", config: startConfig(kind, number) },
      },
    ]);
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    const kind = event.dataTransfer.getData(DRAG_TYPE) as api.NodeType;
    if (KINDS.includes(kind)) {
      addNode(kind, screenToFlowPosition({ x: event.clientX, y: event.clientY }));
    }
  }

  const onConnect = useCallback(
    (c: Connection) => {
      if (c.source === c.target) return;
      setEdges((all) =>
        addEdge({ ...c, id: `${c.source}-${c.sourceHandle ?? "out"}-${c.target}` }, all),
      );
    },
    [setEdges],
  );

  const selected = nodes.find((n) => n.selected) ?? null;

  function patchSelected(change: (data: FlowNodeType["data"]) => FlowNodeType["data"]) {
    if (!selected) return;
    setNodes((all) => all.map((n) => (n.id === selected.id ? { ...n, data: change(n.data) } : n)));
  }

  function deleteSelected() {
    if (!selected) return;
    setNodes((all) => all.filter((n) => n.id !== selected.id));
    setEdges((all) => all.filter((e) => e.source !== selected.id && e.target !== selected.id));
  }

  async function act(work: () => Promise<void>) {
    setBusy(true);
    setMessage("");
    try {
      await work();
    } catch (err) {
      fail(err);
    } finally {
      setBusy(false);
    }
  }

  const check = () =>
    act(async () => {
      const result = await api.validateWorkflow(token, toSpec(nodes, edges));
      setProblems(result.problems);
      if (result.valid) setMessage("Valid. Run pannalaam.");
    });

  const save = () =>
    act(async () => {
      const item = await api.saveWorkflow(token, currentId, {
        name: name.trim(),
        description: "",
        spec: toSpec(nodes, edges),
      });
      setCurrentId(item.id);
      setSaved(await api.fetchWorkflows(token));
      setMessage("Saved");
    });

  const remove = () =>
    act(async () => {
      if (currentId === null || !window.confirm(`Delete "${name}"?`)) return;
      await api.deleteWorkflow(token, currentId);
      setSaved(await api.fetchWorkflows(token));
      load({ nodes: [], edges: [] }, "My workflow", null);
    });

  const start = () =>
    act(async () => {
      setProblems([]);
      const spec = toSpec(nodes, edges);
      // An empty box means "use the default value of the input node"
      const names = new Set(spec.nodes.filter((n) => n.type === "input").map((n) => String(n.config.name ?? "").trim()));
      const inputs = Object.fromEntries(
        Object.entries(values).filter(([key, value]) => names.has(key) && value !== ""),
      );
      const started = await api.startRun(token, { spec, inputs, workflow_id: currentId });
      runIdRef.current = started.id;
      setRun(started);
      // A short workflow can finish before the first WebSocket frame is matched
      await refreshRun(started.id);
    });

  const cancel = () =>
    act(async () => {
      if (run) setRun(await api.cancelRun(token, run.id));
    });

  // Run state (or a validation problem) colours the node
  const shown = useMemo(
    () =>
      nodes.map((n) => {
        const state = problems.some((p) => p.node_id === n.id) ? "error" : run?.nodes[n.id]?.state;
        return { ...n, data: { ...n.data, state } };
      }),
    [nodes, problems, run],
  );

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <input
          value={name}
          maxLength={100}
          onChange={(e) => setName(e.target.value)}
          aria-label="Workflow name"
          className={field}
        />
        <button type="button" className={button} disabled={busy || !name.trim()} onClick={() => void save()}>
          Save
        </button>
        <button type="button" className={button} disabled={busy} onClick={() => void check()}>
          Validate
        </button>
        <button type="button" className={button} onClick={() => load({ nodes: [], edges: [] }, "My workflow", null)}>
          New
        </button>
        {currentId !== null && (
          <button type="button" className={button} disabled={busy} onClick={() => void remove()}>
            Delete
          </button>
        )}
        <select
          aria-label="Open a saved workflow"
          className={field}
          value={currentId ?? ""}
          onChange={(e) => {
            const item = saved.find((w) => w.id === Number(e.target.value));
            if (item) load(item.spec, item.name, item.id);
          }}
        >
          <option value="">-- open saved --</option>
          {saved.map((w) => (
            <option key={w.id} value={w.id}>
              {w.name}
            </option>
          ))}
        </select>
        <select
          aria-label="Start from a template"
          className={field}
          value=""
          onChange={(e) => {
            const item = catalog?.templates.find((t) => t.id === e.target.value);
            if (item) load(item.spec, item.name, null);
          }}
        >
          <option value="">-- template --</option>
          {catalog?.templates.map((t) => (
            <option key={t.id} value={t.id}>
              {t.name}
            </option>
          ))}
        </select>
      </div>

      {message && (
        <p role="status" className="text-sm text-amber-300">
          {message}
        </p>
      )}
      {problems.length > 0 && (
        <ul className="rounded-lg border border-red-800 p-2 text-sm text-red-300">
          {problems.map((p, i) => (
            <li key={i}>
              {p.node_id ? `${p.node_id}: ` : ""}
              {p.message}
            </li>
          ))}
        </ul>
      )}

      <div className="flex flex-wrap gap-2" aria-label="Node palette">
        {KINDS.map((kind) => (
          <button
            key={kind}
            type="button"
            draggable
            onDragStart={(e) => e.dataTransfer.setData(DRAG_TYPE, kind)}
            onClick={() => addNode(kind)}
            className={`${button} cursor-grab`}
          >
            + {KIND_NAMES[kind]}
          </button>
        ))}
      </div>

      <div className="grid gap-3 lg:grid-cols-[1fr_20rem]">
        <div
          className="h-[65vh] min-h-96 overflow-hidden rounded-lg border border-slate-800"
          onDrop={onDrop}
          onDragOver={(e) => e.preventDefault()}
        >
          <ReactFlow
            nodes={shown}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            deleteKeyCode={["Delete", "Backspace"]}
            // OmniGen is always dark: the library stylesheet switches on this class
            className="dark"
            defaultEdgeOptions={{ style: { stroke: "#94a3b8" } }}
          >
            <Background />
            <Controls />
          </ReactFlow>
        </div>

        <div className="flex flex-col gap-3">
          <Section title="Node settings">
            {selected ? (
              <NodeSettings
                node={selected}
                catalog={catalog}
                onLabel={(label) => patchSelected((data) => ({ ...data, label }))}
                onConfig={(key, value) =>
                  patchSelected((data) => {
                    const config = { ...data.config };
                    if (value === null) delete config[key];
                    else config[key] = value;
                    return { ...data, config };
                  })
                }
                onDelete={deleteSelected}
              />
            ) : (
              <p className="text-xs text-slate-400">
                Node-a drag pannunga (illa click), dot-la irundhu dot-ku connect pannunga.
              </p>
            )}
          </Section>

          <RunPanel
            inputNodes={toSpec(nodes, []).nodes.filter((n) => n.type === "input")}
            values={values}
            onValue={(key, value) => setValues((all) => ({ ...all, [key]: value }))}
            run={run}
            history={history}
            busy={busy}
            onRun={() => void start()}
            onCancel={() => void cancel()}
            onShow={(item) => {
              runIdRef.current = item.id;
              setRun(item);
            }}
          />
        </div>
      </div>
    </div>
  );
}

export default function WorkflowEditor(props: Props) {
  return (
    <ReactFlowProvider>
      <Editor {...props} />
    </ReactFlowProvider>
  );
}