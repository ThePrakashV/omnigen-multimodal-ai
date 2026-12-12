"use client";

import { useCallback, useState } from "react";
import ExtractPanel from "@/components/knowledge/ExtractPanel";
import FactReview from "@/components/knowledge/FactReview";
import GraphExplorer from "@/components/knowledge/GraphExplorer";
import { ApiError } from "@/lib/api";
import { searchEntities } from "@/lib/knowledgeApi";

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function KnowledgePanel({ token, onAuthExpired }: Props) {
  const [error, setError] = useState<string | null>(null);
  // Goes up after every change, so the list, the conflicts and the graph load again
  const [version, setVersion] = useState(0);
  const [entityId, setEntityId] = useState<number | null>(null);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Knowledge data load aagala.");
    },
    [onAuthExpired],
  );

  const changed = useCallback(() => {
    setError(null);
    setVersion((v) => v + 1);
  }, []);

  const show = useCallback(
    (name: string) => {
      searchEntities(token, name)
        .then(({ items }) => {
          const match = items.find((item) => item.name === name);
          if (!match) return;
          setEntityId(match.id);
          window.scrollTo({ top: 0, behavior: "smooth" });
        })
        .catch(fail);
    },
    [token, fail],
  );

  return (
    <div className="flex flex-col gap-4">
      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300"
        >
          <span>{error}</span>
          <button className="underline" onClick={() => setError(null)}>
            Close
          </button>
        </div>
      )}
      <GraphExplorer
        token={token}
        entityId={entityId}
        version={version}
        onSelect={setEntityId}
        onError={fail}
      />
      <ExtractPanel token={token} onChanged={changed} onError={fail} />
      <FactReview
        token={token}
        version={version}
        onChanged={changed}
        onShow={show}
        onError={fail}
      />
    </div>
  );
}