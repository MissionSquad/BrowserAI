type Slice = { file: string; offset: number; bytes: number };
export type Expansion = { name: string; packed: Slice; scales: Slice };
export type Stage = {
  graph: string;
  shards: string[];
  states?: Record<string, string>;
  outputs?: string[];
  expand?: Expansion[];
};

// Leave a real token for each branch so its final hidden state remains the readout position.
export function commonPrefix(sequences: readonly number[][]) {
  if (sequences.length < 2) return 0;
  const first = sequences[0];
  const max = Math.min(...sequences.map((ids) => ids.length)) - 1;
  let n = 0;
  while (n < max && sequences.every((ids) => ids[n] === first[n])) n++;
  return n;
}

// Signed FP16 scales and offset-binary MLAS blocks of 32 unsigned bytes.
export function expandInt8(spec: Expansion, files: Map<string, Uint8Array>) {
  const view = (s: Slice) => {
    const file = files.get(s.file);
    if (
      !file ||
      !Number.isSafeInteger(s.offset) ||
      !Number.isSafeInteger(s.bytes) ||
      s.bytes < 1 ||
      s.offset < 0 ||
      s.offset + s.bytes > file.length
    )
      throw Error("Invalid external INT8 span");
    return file.subarray(s.offset, s.offset + s.bytes);
  };
  const q = view(spec.packed),
    raw = view(spec.scales);
  if (
    q.length !== raw.length * 16 ||
    raw.length % 2 !== 0 ||
    q.length > 256 * 1024 * 1024
  )
    throw Error("Unsupported INT8 layout");
  const half = (
    globalThis as unknown as {
      Float16Array?: new (
        buffer: ArrayBufferLike,
        offset?: number,
        length?: number,
      ) => { [i: number]: number };
    }
  ).Float16Array;
  if (!half) throw Error("INT8 expansion requires Float16Array");
  const scales = new half(raw.buffer, raw.byteOffset, raw.length / 2);
  const result = new Uint8Array(q.length * 2);
  const target = new half(result.buffer);
  for (let block = 0, k = 0; k < q.length; block++) {
    const scale = scales[block];
    if (!Number.isFinite(scale)) throw Error("Nonfinite INT8 scale");
    const end = k + 32;
    for (; k < end; k++) target[k] = (q[k] - 128) * scale;
  }
  return { path: spec.name, data: result };
}
