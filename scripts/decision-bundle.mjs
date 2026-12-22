import { build } from "esbuild";
import { copyFile, mkdir } from "node:fs/promises";
await mkdir("decision-demo", { recursive: true });
await build({
  entryPoints: { sdk: "src/index.ts", worker: "src/decision/worker.ts" },
  bundle: true,
  platform: "browser",
  format: "esm",
  target: "es2022",
  outdir: "decision-demo",
  splitting: true,
  conditions: ["onnxruntime-web-use-extern-wasm"],
});
for (const ext of ["mjs", "wasm"]) {
  const file = "ort-wasm-simd-threaded.asyncify." + ext;
  await copyFile(
    "node_modules/onnxruntime-tdt/dist/" + file,
    "decision-demo/" + file,
  );
}
await copyFile("examples/decision.html", "decision-demo/index.html");
