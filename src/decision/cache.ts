// A single embedding can exceed the browser's per-entry cache limit.
export const DECISION_CACHE = "browserai-decision-v1";
const CHUNK = 32 * 1024 * 1024;
export function parts(url: string, bytes: number) {
  if (!Number.isSafeInteger(bytes) || bytes < 1 || bytes >= 2 ** 31)
    throw new RangeError("Invalid file length");
  return Array.from(
    { length: Math.ceil(bytes / CHUNK) },
    (_, i) => url + "?part=" + i,
  );
}
export async function readParts(cache: Cache, url: string, bytes: number) {
  const names = parts(url, bytes);
  if (!(await cache.match(names.at(-1)!))) return;
  const data = new Uint8Array(bytes);
  for (const [i, name] of names.entries()) {
    const r = await cache.match(name);
    if (!r) return;
    const block = await r.arrayBuffer();
    if (block.byteLength !== Math.min(bytes - i * CHUNK, CHUNK)) return;
    data.set(new Uint8Array(block), i * CHUNK);
  }
  return data.buffer;
}
export async function writeParts(cache: Cache, url: string, data: ArrayBuffer) {
  for (const [i, name] of parts(url, data.byteLength).entries()) {
    await cache.put(name, new Response(data.slice(i * CHUNK, (i + 1) * CHUNK)));
  }
}
export async function decisionCacheStatus() {
  const cache =
    typeof caches !== "undefined" && (await caches.has(DECISION_CACHE))
      ? await caches.open(DECISION_CACHE)
      : undefined;
  const keys = (await cache?.keys()) ?? [];
  const manifests = keys.filter((k) => k.url.endsWith("/manifest.json"));
  const urls = new Set(keys.map((k) => k.url));
  let downloaded = false;
  for (const key of manifests) {
    const res = await cache?.match(key);
    if (!res) continue;
    const m = await res.json();
    const variants = [
      m.stages ?? [{ graph: "model.onnx" }],
      ...Object.values(m.optimized ?? {}),
    ] as { graph: string }[][];
    if (
      variants.some((stages) =>
        [
          ...m.shards,
          ...stages.map((s) => s.graph),
          "tokenizer.json",
          "tokenizer_config.json",
          "recipe.json",
        ].every((p) =>
          parts(new URL(p, key.url).href, m.files[p].bytes).every((url) =>
            urls.has(url),
          ),
        ),
      )
    )
      downloaded = true;
  }
  return {
    downloaded,
    matchedEntries: keys.length,
    storageKinds: keys.length ? ["cache-storage"] : [],
    sampleKeys: manifests.map((k) => k.url),
  };
}
export async function deleteDecisionCache() {
  const supported = typeof caches !== "undefined";
  return {
    kind: "cache-storage" as const,
    name: DECISION_CACHE,
    supported,
    cleared: supported && (await caches.delete(DECISION_CACHE)),
  };
}
