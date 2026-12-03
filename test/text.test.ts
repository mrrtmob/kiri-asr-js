import { describe, expect, it } from "vitest";
import { cer, normalizeText } from "../src/index.js";
import { reference } from "./helpers.js";

describe("text", () => {
  it("normalises text as Python does", () => {
    for (const fx of reference.normalize) expect(normalizeText(fx.in), JSON.stringify(fx.in)).toBe(fx.out);
    expect(normalizeText(null)).toBe("");
    expect(normalizeText(undefined)).toBe("");
  });

  it("computes the same CER as Python", () => {
    for (const fx of reference.cer) expect(cer(fx.ref, fx.hyp)).toBe(fx.cer);
    expect(() => cer("", "abc")).toThrow(/empty reference/);
    expect(() => cer(" ។ ", "abc")).toThrow(/empty reference/);
  });
});
