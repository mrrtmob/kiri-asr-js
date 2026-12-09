/** The Khmer word splitter against the Python package: same text, same words. */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { clusters, DEFAULT_KHMER_WORDS_URL, loadKhmerWords, parseKhmerWords } from "../src/index.js";
import { FIXTURES } from "./helpers.js";

// text -> words as kiri_asr.split_words gives them (the same file is in the Python package's tests)
const cases = JSON.parse(readFileSync(join(FIXTURES, "khmer_words_cases.json"), "utf-8")) as [string, string[]][];

describe("Khmer word splitter", () => {
  it(`splits all ${cases.length} texts as Python does`, async () => {
    const split = await loadKhmerWords();
    expect(cases.length).toBeGreaterThan(300);
    const different = cases.filter(([text, words]) => split(text).join("|") !== words.join("|")).map(([text]) => text);
    expect(different).toEqual([]);
    for (const [text] of cases) expect(split(text).join("")).toBe(text);
  });

  it("reads the data from a URL, from bytes, packed or unpacked", async () => {
    expect(DEFAULT_KHMER_WORDS_URL.protocol).toBe("file:");
    const packed = new Uint8Array(readFileSync(DEFAULT_KHMER_WORDS_URL));
    const fromBytes = await loadKhmerWords(packed);
    expect(fromBytes("សួស្តីខ្ញុំឈ្មោះគីរី")).toEqual(["សួស្តី", "ខ្ញុំ", "ឈ្មោះ", "គីរី"]);
    const unpacked = new Uint8Array(await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    const model = await parseKhmerWords(unpacked);
    expect(model.weights.size).toBeGreaterThan(100000);
    expect(await loadKhmerWords()).toBe(await loadKhmerWords());        // loaded once
  });

  it("keeps a consonant with what is attached to it", () => {
    expect(clusters("ស្ត្រី")).toEqual(["ស្ត្រី"]);
    expect(clusters("កាខា១២៣")).toEqual(["កា", "ខា", "១២៣"]);
    expect(clusters("កKiriខ")).toEqual(["ក", "Kiri", "ខ"]);
  });

  it("handles spaces and empty text", async () => {
    const split = await loadKhmerWords();
    expect(split("")).toEqual([]);
    expect(split("   ")).toEqual([]);
    expect(split("សួស្តី ខ្ញុំឈ្មោះគីរី")).toEqual(["សួស្តី", "ខ្ញុំ", "ឈ្មោះ", "គីរី"]);
  });
});
