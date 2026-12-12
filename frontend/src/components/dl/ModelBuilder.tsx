"use client";

import { useState } from "react";
import type { DlArch, DlStatus, ModelSettings, TrainingSettings } from "@/lib/dlTypes";

interface Props {
  status: DlStatus;
  busy: boolean;
  onTrain: (model: ModelSettings, training: TrainingSettings) => void;
}

const ARCH_LABEL: Record<DlArch, string> = {
  ann: "ANN (dense layers)",
  cnn: "CNN (convolution)",
  rnn: "RNN",
  lstm: "LSTM",
  transformer: "Transformer",
};

function toNumber(text: string): number | null {
  const trimmed = text.trim();
  const value = Number(trimmed);
  return trimmed !== "" && Number.isFinite(value) ? value : null;
}

function toWhole(text: string): number | null {
  const value = toNumber(text);
  return value !== null && Number.isInteger(value) ? value : null;
}

function toWholeList(text: string): number[] | null {
  const parts = text
    .split(",")
    .map((part) => part.trim())
    .filter((part) => part !== "");
  if (parts.length === 0) {
    return null;
  }
  const values = parts.map(toWhole);
  return values.every((v): v is number => v !== null) ? (values as number[]) : null;
}

function list(values: number[] | undefined, fallback: string): string {
  return values && values.length > 0 ? values.join(", ") : fallback;
}

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="flex flex-col gap-1 text-xs text-slate-300">
      <span>{label}</span>
      {children}
      {hint ? <span className="text-slate-500">{hint}</span> : null}
    </label>
  );
}

const INPUT = "rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm text-slate-100";

export default function ModelBuilder({ status, busy, onTrain }: Props) {
  const first = status.architectures[0];
  const defaults = status.model_defaults[first];
  const training = status.training.defaults;

  const [arch, setArch] = useState<DlArch>(first);
  const [dataset, setDataset] = useState<string>(
    status.datasets.find((d) => d.archs.includes(first))?.name ?? "",
  );
  const [dropout, setDropout] = useState(String(defaults.dropout));
  const [hiddenSizes, setHiddenSizes] = useState(list(defaults.hidden_sizes, "32, 16"));
  const [activation, setActivation] = useState(defaults.activation ?? "relu");
  const [channels, setChannels] = useState(list(defaults.channels, "8, 16"));
  const [hiddenSize, setHiddenSize] = useState(String(defaults.hidden_size ?? 32));
  const [numLayers, setNumLayers] = useState(String(defaults.num_layers ?? 1));
  const [dModel, setDModel] = useState(String(defaults.d_model ?? 32));
  const [nHeads, setNHeads] = useState(String(defaults.n_heads ?? 2));
  const [ffDim, setFfDim] = useState(String(defaults.ff_dim ?? 64));
  const [epochs, setEpochs] = useState(String(training.epochs));
  const [batchSize, setBatchSize] = useState(String(training.batch_size));
  const [learningRate, setLearningRate] = useState(String(training.learning_rate));
  const [optimizer, setOptimizer] = useState(training.optimizer);
  const [seed, setSeed] = useState(String(training.seed));
  const [problem, setProblem] = useState<string | null>(null);

  const choices = status.datasets.filter((d) => d.archs.includes(arch));
  const chosen = choices.find((d) => d.name === dataset) ?? choices[0] ?? null;

  function changeArch(next: DlArch) {
    const d = status.model_defaults[next];
    setArch(next);
    setDataset(status.datasets.find((item) => item.archs.includes(next))?.name ?? "");
    setDropout(String(d.dropout));
    setHiddenSizes(list(d.hidden_sizes, "32, 16"));
    setActivation(d.activation ?? "relu");
    setChannels(list(d.channels, "8, 16"));
    setHiddenSize(String(d.hidden_size ?? 32));
    setNumLayers(String(d.num_layers ?? 1));
    setDModel(String(d.d_model ?? 32));
    setNHeads(String(d.n_heads ?? 2));
    setFfDim(String(d.ff_dim ?? 64));
    setProblem(null);
  }

  function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!chosen) {
      setProblem("No dataset fits this network.");
      return;
    }
    const drop = toNumber(dropout);
    const epochCount = toWhole(epochs);
    const batch = toWhole(batchSize);
    const rate = toNumber(learningRate);
    const seedValue = toWhole(seed);
    if (drop === null || epochCount === null || batch === null || rate === null || seedValue === null) {
      setProblem("Dropout, epochs, batch size, learning rate and seed must be numbers (epochs, batch size and seed whole numbers).");
      return;
    }

    const base: ModelSettings = { arch, task: chosen.task, dropout: drop };
    let model: ModelSettings = base;
    if (arch === "ann") {
      const sizes = toWholeList(hiddenSizes);
      if (!sizes) {
        setProblem("Hidden sizes: whole numbers separated by commas, for example 32, 16.");
        return;
      }
      model = { ...base, hidden_sizes: sizes, activation };
    } else if (arch === "cnn") {
      const maps = toWholeList(channels);
      if (!maps) {
        setProblem("Channels: whole numbers separated by commas, for example 8, 16.");
        return;
      }
      model = { ...base, channels: maps };
    } else if (arch === "rnn" || arch === "lstm") {
      const size = toWhole(hiddenSize);
      const layers = toWhole(numLayers);
      if (size === null || layers === null) {
        setProblem("Hidden size and layers must be whole numbers.");
        return;
      }
      model = { ...base, hidden_size: size, num_layers: layers };
    } else {
      const dm = toWhole(dModel);
      const heads = toWhole(nHeads);
      const layers = toWhole(numLayers);
      const ff = toWhole(ffDim);
      if (dm === null || heads === null || layers === null || ff === null) {
        setProblem("Model size, heads, layers and feed-forward size must be whole numbers.");
        return;
      }
      model = { ...base, d_model: dm, n_heads: heads, num_layers: layers, ff_dim: ff };
    }

    setProblem(null);
    onTrain(model, {
      dataset: chosen.name,
      epochs: epochCount,
      batch_size: batch,
      learning_rate: rate,
      optimizer,
      seed: seedValue,
    });
  }

  const limits = status.model_limits;

  return (
    <form
      onSubmit={handleSubmit}
      aria-label="Model builder"
      className="flex flex-col gap-3 rounded-lg border border-slate-700 p-3"
    >
      <h2 className="text-sm font-semibold">1. Build and train a network</h2>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Field label="Network">
          <select
            value={arch}
            onChange={(e) => changeArch(e.target.value as DlArch)}
            className={INPUT}
          >
            {status.architectures.map((item) => (
              <option key={item} value={item}>
                {ARCH_LABEL[item]}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Dataset" hint={chosen ? `${chosen.task}: ${chosen.description}` : undefined}>
          <select
            value={chosen?.name ?? ""}
            onChange={(e) => setDataset(e.target.value)}
            className={INPUT}
          >
            {choices.map((item) => (
              <option key={item.name} value={item.name}>
                {item.title}
              </option>
            ))}
          </select>
        </Field>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {arch === "ann" ? (
          <>
            <Field
              label="Hidden layer sizes"
              hint={`up to ${limits.max_hidden_layers} layers, each 1 to ${limits.max_width}`}
            >
              <input value={hiddenSizes} onChange={(e) => setHiddenSizes(e.target.value)} className={INPUT} />
            </Field>
            <Field label="Activation">
              <select value={activation} onChange={(e) => setActivation(e.target.value)} className={INPUT}>
                {status.activations.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </Field>
          </>
        ) : null}

        {arch === "cnn" ? (
          <Field
            label="Convolution channels"
            hint={`up to ${limits.max_conv_layers} blocks, each 1 to ${limits.max_channels}`}
          >
            <input value={channels} onChange={(e) => setChannels(e.target.value)} className={INPUT} />
          </Field>
        ) : null}

        {arch === "rnn" || arch === "lstm" ? (
          <>
            <Field label="Hidden size" hint={`1 to ${limits.max_recurrent_hidden}`}>
              <input value={hiddenSize} onChange={(e) => setHiddenSize(e.target.value)} className={INPUT} />
            </Field>
            <Field label="Layers" hint={`1 to ${limits.max_recurrent_layers}`}>
              <input value={numLayers} onChange={(e) => setNumLayers(e.target.value)} className={INPUT} />
            </Field>
          </>
        ) : null}

        {arch === "transformer" ? (
          <>
            <Field label="Model size (d_model)" hint={`8 to ${limits.max_d_model}, divisible by the heads`}>
              <input value={dModel} onChange={(e) => setDModel(e.target.value)} className={INPUT} />
            </Field>
            <Field label="Attention heads">
              <select value={nHeads} onChange={(e) => setNHeads(e.target.value)} className={INPUT}>
                {limits.heads.map((item) => (
                  <option key={item} value={String(item)}>
                    {item}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Encoder layers" hint={`1 to ${limits.max_encoder_layers}`}>
              <input value={numLayers} onChange={(e) => setNumLayers(e.target.value)} className={INPUT} />
            </Field>
            <Field label="Feed-forward size" hint={`8 to ${limits.max_ff_dim}`}>
              <input value={ffDim} onChange={(e) => setFfDim(e.target.value)} className={INPUT} />
            </Field>
          </>
        ) : null}

        <Field label="Dropout" hint={`0 to ${limits.max_dropout}`}>
          <input value={dropout} onChange={(e) => setDropout(e.target.value)} className={INPUT} />
        </Field>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <Field label="Epochs" hint={`max ${status.limits.max_epochs}`}>
          <input value={epochs} onChange={(e) => setEpochs(e.target.value)} className={INPUT} />
        </Field>
        <Field label="Batch size" hint={`max ${status.limits.max_batch_size}`}>
          <input value={batchSize} onChange={(e) => setBatchSize(e.target.value)} className={INPUT} />
        </Field>
        <Field label="Learning rate">
          <input value={learningRate} onChange={(e) => setLearningRate(e.target.value)} className={INPUT} />
        </Field>
        <Field label="Optimizer">
          <select value={optimizer} onChange={(e) => setOptimizer(e.target.value)} className={INPUT}>
            {status.training.optimizers.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Seed">
          <input value={seed} onChange={(e) => setSeed(e.target.value)} className={INPUT} />
        </Field>
      </div>

      {problem ? (
        <p role="alert" className="text-xs text-amber-300">
          {problem}
        </p>
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-slate-500">
          CPU only, {status.limits.torch_threads} threads, up to {status.limits.max_params.toLocaleString()} weights.
        </p>
        <button
          type="submit"
          disabled={busy || !chosen}
          className="rounded-lg border border-indigo-500 bg-indigo-950 px-4 py-1 text-sm hover:bg-indigo-900 disabled:opacity-50"
        >
          {busy ? "A job is running..." : "Train"}
        </button>
      </div>
    </form>
  );
}