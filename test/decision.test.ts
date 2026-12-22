import { describe, it, expect } from "vitest";
import {
  canonical,
  score,
  parseDecisionJSON,
  branches,
} from "../src/decision/lg.js";
import { BrowserAI } from "../src/client.js";
import { modelSlots, getModelPreset } from "../src/models.js";

describe("LG decisions", () => {
  it("keeps ordered decisions separate from text generation", async () => {
    expect(modelSlots(getModelPreset("lg-decision-4b"))).toEqual(["decision"]);
    const ai = new BrowserAI();
    expect(ai.decisionModel()).toBeUndefined();
    await expect(ai.decide("{}")).rejects.toThrow("Load a decision");
  });
  it("retains timestamp precision and floating point spelling", () => {
    expect(
      canonical(
        parseDecisionJSON('{"z":13.0,"a":1784628233000000000,"b":0.00001}'),
      ),
    ).toBe('{"a":1784628233000000000,"b":1e-05,"z":13.0}');
    expect(() => canonical(NaN)).toThrow();
  });
  it("scores nine truth bins and orders ties", () => {
    const b = {
      question: { type: "noul" as const },
      options: ["false", "true"],
      symbols: [..."123456789"],
    };
    expect(score(b, Array(9).fill(0))).toMatchObject({
      noul: expect.closeTo(0.5, 6),
    });
    expect(score(b, [100, ...Array(8).fill(0)])).toMatchObject({ noul: 0.01 });
    expect(() => score(b, [NaN])).toThrow();
    expect(
      score(
        {
          question: { type: "choice", criteria: { z: "", a: "" } },
          options: ["z", "a"],
          symbols: ["A", "B"],
        },
        [1, 1],
      ),
    ).toMatchObject({ choice: "z", confidence: 0.5 });
    expect(
      score(
        {
          question: { type: "score", criteria: ["low", "high"] },
          options: ["0", "1"],
          symbols: ["0", "1"],
        },
        [0, 0],
      ),
    ).toMatchObject({ score: 0.5, legend: { "0": "low", "1": "high" } });
  });
  it("rejects missing candidates and overflow before inference", () => {
    const req = { state: "x", questions: { q: { type: "noul" as const } } };
    const recipe = {
      system: "",
      template: "__SYSTEM____USER__",
      extended: [],
      tokens: {},
    };
    const tok = { encode: () => ({ ids: [1, 2] }) } as unknown as Parameters<
      typeof branches
    >[2];
    expect(() => branches(req, recipe, tok, 1)).toThrow("context");
    expect(() => branches(req, recipe, tok, 10)).toThrow("candidate");
  });
});

import { parts } from "../src/decision/cache.js";
it("chunks the LG embedding into cacheable entries", () => {
  expect(parts("https://example.org/weights.bin", 1271398400)).toHaveLength(38);
  expect(() => parts("x", 2 ** 31)).toThrow();
});

import { commonPrefix, expandInt8 } from "../src/decision/optimization.js";
describe("branch reuse", () => {
  it("keeps the final token, including duplicate and length-one branches", () => {
    expect(
      commonPrefix([
        [1, 2, 3],
        [1, 2, 4],
        [1, 3],
      ]),
    ).toBe(1);
    expect(
      commonPrefix([
        [1, 2],
        [1, 2],
      ]),
    ).toBe(1);
    expect(commonPrefix([[1], [1, 2]])).toBe(0);
    expect(commonPrefix([[1, 2]])).toBe(0);
  });
  it("rejects a malformed MLAS scale span before memory allocation", () => {
    expect(() =>
      expandInt8(
        {
          name: "out",
          packed: { file: "a", offset: 0, bytes: 32 },
          scales: { file: "a", offset: 32, bytes: 2 },
        },
        new Map([["a", new Uint8Array(32)]]),
      ),
    ).toThrow("span");
  });
});

it("validates optional MLAS expansion on clients with native FP16", () => {
  if (!("Float16Array" in globalThis)) return;
  const q = new Uint8Array(34);
  q.set([0, 127, 128, 129, 255]);
  q.set([0, 0x38], 32);
  const out = expandInt8(
    {
      name: "a",
      packed: { file: "f", offset: 0, bytes: 32 },
      scales: { file: "f", offset: 32, bytes: 2 },
    },
    new Map([["f", q]]),
  );
  expect([...new Uint16Array(out.data.buffer).slice(0, 5)]).toEqual([
    0xd400, 0xb800, 0, 0x3800, 0x53f0,
  ]);
});
