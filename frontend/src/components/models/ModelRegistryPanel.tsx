"use client";

import { useCallback, useEffect, useState } from "react";
import ModelCard from "@/components/models/ModelCard";
import RegisterForm from "@/components/models/RegisterForm";
import { ApiError } from "@/lib/api";
import {
  deleteModel,
  deleteVersion,
  downloadFile,
  fetchExportOptions,
  fetchModels,
  registerModel,
  setStage,
  verifyVersion,
  type ExportOption,
  type RegisteredModel,
} from "@/lib/modelRegistryApi";

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function ModelRegistryPanel({ token, onAuthExpired }: Props) {
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [exports, setExports] = useState<ExportOption[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Model registry action aagala.");
    },
    [onAuthExpired],
  );

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchModels(token), fetchExportOptions(token)])
      .then(([list, options]) => {
        if (cancelled) return;
        setModels(list);
        setExports(options);
        setLoaded(true);
      })
      .catch((err: unknown) => {
        if (!cancelled) fail(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, refreshKey, fail]);

  // Every change: run it, show the result, load the list again
  async function run(work: () => Promise<string>): Promise<boolean> {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      setNotice(await work());
      return true;
    } catch (err) {
      fail(err);
      return false;
    } finally {
      setBusy(false);
      setRefreshKey((key) => key + 1);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}
      {notice && (
        <p role="status" className="rounded-lg bg-emerald-950 px-3 py-2 text-sm text-emerald-300">
          {notice}
        </p>
      )}

      <RegisterForm
        exports={exports}
        names={models.map((m) => m.name)}
        busy={busy}
        onRegister={(body) =>
          run(async () => {
            const model = await registerModel(token, body);
            return `${model.name} v${model.versions[0].version} register aachu.`;
          })
        }
      />

      {loaded && models.length === 0 && (
        <p className="text-sm text-slate-400">Register panna models innum illa.</p>
      )}

      {models.map((model) => (
        <ModelCard
          key={model.id}
          model={model}
          busy={busy}
          onStage={(version, stage) =>
            void run(async () => {
              await setStage(token, model.id, version, stage);
              return `${model.name} v${version} ippo "${stage}".`;
            })
          }
          onVerify={(version) =>
            void run(async () => {
              const result = await verifyVersion(token, model.id, version);
              if (!result.ok) throw new Error(`${model.name} v${version}: files maari irukku!`);
              return `${model.name} v${version}: files sari (SHA-256 match).`;
            })
          }
          onDownload={(version, kind) => {
            setError(null);
            downloadFile(token, model.id, version, kind).catch(fail);
          }}
          onDeleteVersion={(version) =>
            void run(async () => {
              await deleteVersion(token, model.id, version);
              return `${model.name} v${version} delete aachu.`;
            })
          }
          onDeleteModel={() =>
            void run(async () => {
              await deleteModel(token, model.id);
              return `${model.name} delete aachu.`;
            })
          }
        />
      ))}
    </div>
  );
}