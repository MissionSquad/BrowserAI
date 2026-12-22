import { loadDecision, type DecisionHandle } from "./runtime.js";

const scope = self as unknown as DedicatedWorkerGlobalScope;
let handle: DecisionHandle | undefined;
const controllers = new Map<number, AbortController>();
scope.onmessage = async ({ data }) => {
  const { id, op, payload } = data;
  if (op === "cancel") {
    controllers.get(id)?.abort();
    return;
  }
  const controller = new AbortController();
  controllers.set(id, controller);
  try {
    let value;
    if (op === "load") {
      handle = await loadDecision({
        ...payload,
        signal: controller.signal,
        progress: (fraction: number, file: string) =>
          scope.postMessage({ id, fraction, file }),
      });
    } else if (op === "decide" && handle) {
      value = await handle.decide(payload, controller.signal);
    } else if (op === "dispose") {
      await handle?.dispose();
      handle = undefined;
    } else throw new Error("Unknown decision operation");
    scope.postMessage({ id, value });
  } catch (e) {
    scope.postMessage({ id, error: String(e) });
  } finally {
    controllers.delete(id);
  }
};
