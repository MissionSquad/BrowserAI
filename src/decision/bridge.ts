import type { DecisionHandle, DecisionOptions } from "./runtime.js";
import type { DecisionResult } from "./lg.js";

export async function loadWorker(
  worker: Worker,
  options: DecisionOptions,
): Promise<DecisionHandle> {
  let next = 0;
  let failure: Error | undefined;
  const calls = new Map<
    number,
    { done: (value: DecisionResult) => void; fail: (e: Error) => void }
  >();
  worker.onmessage = ({ data }) => {
    if (data.fraction !== undefined) {
      options.progress?.(data.fraction, data.file);
      return;
    }
    const call = calls.get(data.id);
    if (data.error) call?.fail(new Error(data.error));
    else call?.done(data.value);
  };
  worker.onerror = (event) => {
    failure = new Error(event.message || "Decision worker failed");
    for (const call of calls.values()) call.fail(failure);
  };
  const send = (op: string, payload?: unknown, signal?: AbortSignal) =>
    new Promise<DecisionResult>((resolve, reject) => {
      if (failure) {
        reject(failure);
        return;
      }
      signal?.throwIfAborted();
      const id = next++;
      const cancel = () => worker.postMessage({ op: "cancel", id });
      const cleanup = () => {
        calls.delete(id);
        signal?.removeEventListener("abort", cancel);
      };
      calls.set(id, {
        done: (value) => {
          cleanup();
          if (signal?.aborted) reject(signal.reason);
          else resolve(value);
        },
        fail: (e) => {
          cleanup();
          reject(signal?.aborted ? signal.reason : e);
        },
      });
      signal?.addEventListener("abort", cancel, { once: true });
      try {
        worker.postMessage({ id, op, payload });
      } catch (e) {
        cleanup();
        reject(e);
      }
    });
  try {
    await send(
      "load",
      {
        baseUrl: new URL(options.baseUrl, location.href).href,
        wasmBaseUrl: new URL(options.wasmBaseUrl, location.href).href,
        cache: options.cache,
        sharedPrefix: options.sharedPrefix,
        expandInt8: options.expandInt8,
        profile: options.profile,
      },
      options.signal,
    );
  } catch (e) {
    worker.terminate();
    throw e;
  }
  return {
    decide: (request, signal) => send("decide", request, signal),
    async dispose() {
      try {
        await send("dispose");
      } finally {
        worker.terminate();
      }
    },
  };
}
