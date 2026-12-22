// Run with Playwright installed in the test workspace. No prompts are submitted to the server.
import { createHash } from "node:crypto";
import { chromium } from "playwright";
import { createServer } from "node:http";
import {
  createReadStream,
  readFileSync,
  statSync,
  appendFileSync,
  existsSync,
} from "node:fs";
import { extname, resolve, basename } from "node:path";
import { once } from "node:events";
const [demo, model, requests, results, mode = "smoke"] = process.argv.slice(2);
if (!results)
  throw Error(
    "Expected DEMO_DIR PACKAGE_DIR INPUT_JSONL OUTPUT_JSONL [smoke|panel]",
  );
const flags = {
  sharedPrefix: process.env.PREFIX === "1",
  expandInt8: process.env.EXPAND8 === "1",
  profile: process.env.PROFILE === "1",
  cache: process.env.NO_CACHE !== "1",
};
const settings = JSON.stringify(flags);
let blockModel = false;
const sha = (value) => createHash("sha256").update(value).digest("hex");
const manifest = readFileSync(resolve(model, "manifest.json"));
const packageHash = sha(manifest);
const source = JSON.parse(manifest).build.model;
const server = createServer((req, res) => {
  try {
    const path = new URL(req.url, "http://localhost").pathname;
    if (blockModel && path.startsWith("/model/"))
      throw Error("Model requests disabled");
    const file = path === "/" ? "index.html" : basename(path);
    if (!/^[\w-][\w.-]*$/.test(file)) throw Error("Invalid file");
    const target = resolve(path.startsWith("/model/") ? model : demo, file);
    const mime =
      {
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".html": "text/html",
        ".json": "application/json",
      }[extname(file)] ?? "application/octet-stream";
    res.writeHead(200, {
      "Content-Type": mime,
      "Content-Length": statSync(target).size,
      "Cache-Control": "no-store",
    });
    createReadStream(target).pipe(res);
  } catch {
    res.writeHead(404);
    res.end();
  }
});
server.listen(0, "127.0.0.1");
await once(server, "listening");
const browser = await chromium.launchPersistentContext("", {
  channel: "chrome",
  headless: true,
  chromiumSandbox: true,
});
try {
  const page = await browser.newPage();
  page.on("pageerror", (e) => console.error(e.message.slice(0, 500)));
  page.on("console", (m) => {
    if (
      m.type() === "error" ||
      m.type() === "warning" ||
      m.text().includes("decision-profile") ||
      (flags.profile &&
        /ExecutionProvider|placed on|assigned to|VerifyEachNode|CPU kernel/i.test(
          m.text(),
        ))
    )
      console.log(m.text().slice(0, 450));
  });
  page.on("worker", (w) => console.log("worker", w.url()));
  await page.goto("http://127.0.0.1:" + server.address().port + "/");
  await page.waitForFunction(() => !!window.benchmark);
  const hardware = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter();
    if (!a || a.info.isFallbackAdapter || !a.features.has("shader-f16"))
      throw Error("Hardware WebGPU FP16 required");
    return { vendor: a.info.vendor, architecture: a.info.architecture };
  });
  console.log(browser.browser()?.version(), hardware);
  const start = Date.now();
  await page.evaluate(
    (flags) => window.benchmark.load("/model/", undefined, flags),
    flags,
  );
  console.log("load ms", Date.now() - start);
  const lines = readFileSync(requests, "utf8").trim().split("\n");
  const previous = existsSync(results)
    ? readFileSync(results, "utf8")
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((row) => JSON.parse(row))
    : [];
  const done = previous.length;
  if (
    done > lines.length ||
    previous.some(
      (r, i) =>
        r.i !== i ||
        r.sha256 !== sha(lines[i]) ||
        r.packageHash !== packageHash ||
        r.settings !== settings,
    )
  )
    throw Error("Refusing to mix benchmark runs");
  const times = previous.map((r) => r.ms);
  for (
    let i = done;
    i < Math.min(lines.length, mode === "smoke" ? 3 : lines.length);
    i++
  ) {
    const row = lines[i];
    const input = row;
    const data = await page.evaluate(async (x) => {
      const t = performance.now();
      const output = await window.benchmark.ai.decide(x);
      return { ms: performance.now() - t, output };
    }, input);
    appendFileSync(
      results,
      JSON.stringify({
        i,
        sha256: sha(input),
        settings,
        source,
        packageHash,
        ...data,
      }) + "\n",
      { mode: 0o600 },
    );
    times.push(data.ms);
    if (i < 3 || i % 25 === 0)
      console.log(i, data.ms, Object.keys(data.output).length);
  }
  await page.evaluate(() => window.benchmark.ai.unload("lg-decision-4b"));
  const sorted = times.slice(1).sort((a, b) => a - b);
  const pct = (p) => sorted[Math.ceil(sorted.length * p) - 1];
  console.log({
    cases: times.length,
    first: times[0],
    p50: pct(0.5),
    p95: pct(0.95),
    p99: pct(0.99),
    casesPerSecond: (1000 * times.length) / times.reduce((a, b) => a + b, 0),
  });
  console.log("released");
  const cache = await page.evaluate(() =>
    window.benchmark.ai.cacheStatus("lg-decision-4b"),
  );
  console.log("cached", cache.downloaded, cache.matchedEntries);
  if (mode === "smoke") {
    if (!cache.downloaded) throw Error("Incomplete model cache");
    blockModel = true;
    const warm = Date.now();
    await page.evaluate(
      (flags) => window.benchmark.load("/model/", undefined, flags),
      flags,
    );
    console.log("warm load ms", Date.now() - warm);
    const second = await page.evaluate(
      (x) => window.benchmark.ai.decide(x),
      lines[0],
    );
    if (
      JSON.stringify(second) !==
      JSON.stringify(
        JSON.parse(readFileSync(results, "utf8").split("\n")[0]).output,
      )
    )
      throw Error("Repeatability mismatch");
    await page.evaluate(() =>
      window.benchmark.ai.deleteModelArtifacts("lg-decision-4b"),
    );
    console.log("warm replay passed and temporary model cache removed");
  }
} finally {
  await browser.close();
  server.close();
}
