import { DECISION_CACHE, parts, readParts, writeParts } from "./cache.js";
/// <reference path="../tdt/runtime-types.d.ts" />
import * as ort from "onnxruntime-tdt/webgpu";
import { commonPrefix, expandInt8, type Stage } from "./optimization.js";
import { Tokenizer } from "@huggingface/tokenizers";
import {
  branches,
  parseDecisionJSON,
  score,
  type Recipe,
  type DecisionRequest,
  type DecisionResult,
} from "./lg.js";

type FileSpec = { bytes: number; sha256: string };
type Input = { name: string; dtype: string; dims: (string | number)[] };
type Manifest = {
  stages?: Stage[];
  optimized?: Partial<Record<"prefix" | "expand8", Stage[]>>;
  version: number;
  recipe: string;
  build: { limit: number };
  files: Record<string, FileSpec>;
  inputs: Input[];
  shards: string[];
  candidateIds: number[];
  output: string;
};
export type DecisionOptions = {
  baseUrl: string;
  wasmBaseUrl: string;
  cache?: boolean;
  sharedPrefix?: boolean;
  expandInt8?: boolean;
  profile?: boolean;
  signal?: AbortSignal;
  progress?: (value: number, file: string) => void;
};
export interface DecisionHandle {
  decide(
    request: DecisionRequest | string,
    signal?: AbortSignal,
  ): Promise<DecisionResult>;
  dispose(): Promise<void>;
}

function tensor(input: Input, ids: number[], past = 0) {
  const dims = input.dims.map((d) => {
    if (typeof d === "number") return d;
    switch (d) {
      case "batch_size":
        return 1;
      case "past_sequence_length":
        return 0;
      case "kv_cache_dim":
        return 256;
      case "total_sequence_length":
        return past + ids.length;
      case "sequence_length":
        return ids.length;
      default:
        throw new Error("Unsupported dimension " + d);
    }
  });
  const n = dims.reduce((a, b) => a * b, 1);
  const values = (i: number) =>
    input.name === "input_ids"
      ? ids[i]
      : input.name === "attention_mask"
        ? 1
        : past + (i % ids.length);
  switch (input.dtype) {
    case "int64":
      return new ort.Tensor(
        "int64",
        BigInt64Array.from({ length: n }, (_, i) => BigInt(values(i))),
        dims,
      );
    case "int32":
      return new ort.Tensor(
        "int32",
        Int32Array.from({ length: n }, (_, i) => values(i)),
        dims,
      );
    case "float16":
      return new ort.Tensor("float16", new Uint16Array(n), dims);
    case "float":
      return new ort.Tensor("float32", new Float32Array(n), dims);
    default:
      throw new Error("Unknown graph input type " + input.dtype);
  }
}

export async function loadDecision(
  options: DecisionOptions,
): Promise<DecisionHandle> {
  const { signal, progress } = options;
  const base = new URL(options.baseUrl.replace(/\/?$/, "/"), location.href);
  const wasm = new URL(options.wasmBaseUrl.replace(/\/?$/, "/"), location.href);
  if (base.origin !== location.origin || wasm.origin !== location.origin)
    throw new Error("Host the model and runtime on the same origin");
  let cache: Cache | undefined;
  try {
    if (options.cache !== false && typeof caches !== "undefined")
      cache = await caches.open(DECISION_CACHE);
  } catch {
    progress?.(0, "cache unavailable");
  }
  const read = async (file: string, spec?: FileSpec) => {
    signal?.throwIfAborted();
    if (!/^[a-zA-Z0-9_-][\w.-]*$/.test(file))
      throw new Error("Invalid artifact name");
    if (!spec && file !== "manifest.json")
      throw new Error("Missing integrity metadata");
    const url = new URL(file, base).href;
    const cached = cache
      ? spec
        ? await readParts(cache, url, spec.bytes)
        : await (await cache.match(url))?.arrayBuffer()
      : undefined;
    let data = cached;
    if (!data) {
      const response = await fetch(url, { signal, redirect: "error" });
      if (!response.ok)
        throw new Error("Decision artifact unavailable: " + file);
      data = await response.arrayBuffer();
    }
    if (spec) {
      const h = Array.from(
        new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
        (v) => v.toString(16).padStart(2, "0"),
      ).join("");
      if (data.byteLength !== spec.bytes || h !== spec.sha256) {
        if (cache)
          for (const name of parts(url, spec.bytes)) await cache.delete(name);
        throw new Error("Integrity error: " + file);
      }
    }
    if (!cached && cache) {
      try {
        if (spec) await writeParts(cache, url, data);
        else await cache.put(url, new Response(data));
      } catch {
        cache = undefined;
        progress?.(0, "cache unavailable");
      }
    }
    return new Uint8Array(data);
  };
  const decode = (data: Uint8Array) =>
    JSON.parse(new TextDecoder().decode(data));
  const m: Manifest = decode(await read("manifest.json"));
  if (m.version !== 1 || m.recipe !== "lg" || m.output !== "lg_logits")
    throw new Error("Unsupported decision graph");
  const variant = options.expandInt8
    ? "expand8"
    : options.sharedPrefix
      ? "prefix"
      : null;
  const stages: Stage[] = variant
    ? (m.optimized?.[variant] ?? [])
    : (m.stages ?? [{ graph: "model.onnx", shards: m.shards }]);
  if (!stages.length)
    throw new Error(
      "Missing optimized variant. Run dmft browser optimize first.",
    );
  const files =
    stages?.reduce((n, s) => n + s.shards.length + 1, 0) ?? m.shards.length + 1;
  let i = 0;
  const artifact = async (file: string) => {
    const result = await read(file, m.files[file]);
    progress?.(++i / (files + 4), file);
    return result;
  };
  const recipe: Recipe = decode(await artifact("recipe.json"));
  const tokenizer = new Tokenizer(
    decode(await artifact("tokenizer.json")),
    decode(await artifact("tokenizer_config.json")),
  );
  const sessions: ort.InferenceSession[] = [];

  const release = async () => {
    await Promise.all(sessions.splice(0).map((s) => s.release()));
  };
  const previousLogLevel = ort.env.logLevel;
  if (options.profile) ort.env.logLevel = "verbose";
  const sharedFiles = new Map<string, Uint8Array>();
  const remaining = new Map<string, number>();
  for (const stage of stages)
    for (const path of stage.shards)
      remaining.set(path, (remaining.get(path) ?? 0) + 1);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = wasm.href;
  try {
    for (const stage of stages) {
      const externalData = [];
      for (const path of stage.shards) {
        const bytes = sharedFiles.get(path);
        const data = bytes ?? (await artifact(path));
        if (bytes) progress?.(++i / (files + 4), path);
        const left = remaining.get(path)! - 1;
        remaining.set(path, left);
        if (left > 0) sharedFiles.set(path, data);
        else sharedFiles.delete(path);
        externalData.push({ path, data });
      }
      const buffers = new Map(externalData.map((f) => [f.path, f.data]));
      for (const spec of stage.expand ?? [])
        externalData.push(expandInt8(spec, buffers));
      const preferredOutputLocation: Record<string, "gpu-buffer"> = {};
      for (const name of [
        ...Object.keys(stage.states ?? {}),
        ...(stage.outputs ?? []),
      ]) {
        if (name !== m.output) preferredOutputLocation[name] = "gpu-buffer";
      }
      sessions.push(
        await ort.InferenceSession.create(await artifact(stage.graph), {
          executionProviders: ["webgpu"],
          externalData,
          preferredOutputLocation,
          ...(options.profile
            ? { logSeverityLevel: 0, logVerbosityLevel: 1 }
            : {}),
        }),
      );
      signal?.throwIfAborted();
    }
  } catch (e) {
    await release();
    throw e;
  } finally {
    sharedFiles.clear();
    if (options.profile) ort.env.logLevel = previousLogLevel;
  }
  const rows = new Map(m.candidateIds.map((id, i) => [id, i]));
  let closed = false;
  if (signal?.aborted) {
    await release();
    signal.throwIfAborted();
  }
  progress?.(1, "ready");
  return {
    async decide(request, abort) {
      if (closed) throw new Error("Decision model unloaded");
      abort?.throwIfAborted();
      const begin = performance.now();
      const plan = branches(
        typeof request === "string" ? parseDecisionJSON(request) : request,
        recipe,
        tokenizer,
        m.build.limit,
      );
      const result: DecisionResult = Object.create(null);
      const prefix = options.sharedPrefix
        ? commonPrefix(plan.map((b) => b.ids))
        : 0;
      const prepared = performance.now();
      const cache = new Map<string, ort.Tensor>();
      const timing: number[] = [];
      async function run(ids: number[], prefill: boolean) {
        const start = performance.now();
        const feeds: Record<string, ort.Tensor> = Object.create(null);
        const owned = new Set<ort.Tensor>();
        try {
          for (const x of m.inputs) {
            const saved = cache.get(x.name);
            if (saved) feeds[x.name] = saved;
            else {
              const value = tensor(x, ids, prefill ? 0 : prefix);
              owned.add(value);
              feeds[x.name] = value;
            }
          }
          for (const [i, session] of sessions.entries()) {
            abort?.throwIfAborted();
            const inputs = Object.fromEntries(
              session.inputNames.map((k) => [k, feeds[k]]),
            );
            const stage = stages[i];
            const outputs = await session.run(
              inputs,
              prefill
                ? session.outputNames
                : (stage.outputs ?? session.outputNames),
            );
            for (const [name, value] of Object.entries(outputs)) {
              const state = stage.states?.[name];
              if (state && prefill) cache.set(state, value);
              else {
                owned.add(value);
                feeds[name] = value;
              }
            }
          }
          abort?.throwIfAborted();
          const output = feeds[m.output];
          if (!output || output.type !== "float32" || output.size !== rows.size)
            throw new Error("Unexpected decision output shape");
          return new Float32Array(output.data as Float32Array);
        } finally {
          for (const v of owned) v.dispose();
          timing.push(performance.now() - start);
        }
      }
      try {
        if (prefix) {
          await run(plan[0].ids.slice(0, prefix), true);
          if (
            cache.size !==
            m.inputs.filter((t) => t.name.startsWith("past")).length
          )
            throw Error("Incomplete prefix state");
        }
        for (const b of plan) {
          const values = await run(b.ids.slice(prefix), false);
          result[b.key] = score(
            b,
            b.candidates.map((id) => values[rows.get(id) ?? -1]),
          );
        }
        if (options.profile)
          console.info(
            "decision-profile",
            JSON.stringify({
              tokens: plan.map((b) => b.ids.length),
              prefix,
              tokenizeMs: prepared - begin,
              forwardMs: timing,
              stateCount: cache.size,
              gpuStates: [...cache.values()].filter(
                (v) => v.location === "gpu-buffer",
              ).length,
            }),
          );
      } finally {
        for (const v of cache.values()) v.dispose();
      }
      return result;
    },
    async dispose() {
      if (!closed) {
        closed = true;
        await release();
      }
    },
  };
}
