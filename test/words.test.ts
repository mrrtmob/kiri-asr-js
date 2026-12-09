/** Word timestamps: the rules on their own, then the recogniser against the Python package. */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { buildWords, MAX_TOKEN_SECONDS, type KiriASR, type Token, type Word } from "../src/index.js";
import { FIXTURES, HAS_MODEL, loadAsr, readWav } from "./helpers.js";

/** Splits after every "ា" and "។", so these tests do not need the real splitter. */
function fakeSplitter(text: string): string[] {
  const out: string[] = [];
  let cur = "";
  for (const c of text) {
    cur += c;
    if (c === "ា" || c === "។") {
      out.push(cur);
      cur = "";
    }
  }
  if (cur) out.push(cur);
  return out;
}

const TOKENS: Token[] = [["▁", 0.0], ["កា", 1.0], ["ខា", 1.2], ["។", 1.28], ["▁hel", 3.0], ["lo", 3.08], ["គា", 3.4]];

describe("buildWords", () => {
  it("keeps the text and puts the words in order", () => {
    const words = buildWords(TOKENS, 0, 4, fakeSplitter);
    expect(words.map((w) => w.text)).toEqual(["កា", "ខា។", "hello", "គា"]);       // punctuation stays with its word
    for (const w of words) expect(w.end).toBeGreaterThan(w.start);
    for (let i = 1; i < words.length; i++) expect(words[i]!.start).toBeGreaterThanOrEqual(words[i - 1]!.end);
  });

  it("ends a word when its last token is written", () => {
    const words = buildWords(TOKENS, 0, 4, fakeSplitter);
    expect([words[0]!.end, words[1]!.end, words[2]!.end]).toEqual([1.0, 1.28, 3.08]);
    expect(words[1]!.start).toBe(1.0);                                          // speech goes on
    expect(words[0]!.start).toBeCloseTo(1.0 - MAX_TOKEN_SECONDS, 6);            // after a pause
    expect(words[2]!.start).toBeCloseTo(3.0 - MAX_TOKEN_SECONDS, 6);
  });

  it("without a splitter, splits Khmer at spaces and script changes only", () => {
    expect(buildWords(TOKENS, 0, 4).map((w) => w.text)).toEqual(["កាខា។", "hello", "គា"]);
  });

  it("shares a token that spans two words between them", () => {
    const words = buildWords([["កាខា", 2.0]], 0, 3, fakeSplitter);
    expect(words.map((w) => w.text)).toEqual(["កា", "ខា"]);
    expect(words[0]!.end).toBe(words[1]!.start);
    expect(words[0]!.end).toBeCloseTo(2.0 - MAX_TOKEN_SECONDS / 2, 6);
  });

  it("ignores a splitter that changes the text, and keeps times inside the segment", () => {
    expect(buildWords([["កាខា", 2.0]], 0, 3, () => ["x"]).map((w) => w.text)).toEqual(["កាខា"]);
    const words = buildWords([["កា", 5.3], ["ខា", 5.3]], 5.0, 5.2, fakeSplitter);  // written during the end padding
    for (const w of words) expect(w.start >= 5.0 && w.start < w.end && w.end <= 5.2).toBe(true);
    expect(buildWords([], 0, 1)).toEqual([]);
  });
});

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const ref: any = JSON.parse(readFileSync(join(FIXTURES, "words_reference.json"), "utf-8"));
const flat = (words: Word[]): [string, number, number][] => words.map((w) => [w.text, w.start, w.end]);

/** Same words; times may differ by the last rounded digit. */
function expectSameWords(js: Word[], python: [string, number, number][], label: string): void {
  expect(js.map((w) => w.text), label).toEqual(python.map((w) => w[0]));
  flat(js).forEach(([, start, end], i) => {
    expect(Math.abs(start - python[i]![1]), `${label} word ${i} start`).toBeLessThan(0.0101);
    expect(Math.abs(end - python[i]![2]), `${label} word ${i} end`).toBeLessThan(0.0101);
  });
}

describe.skipIf(!HAS_MODEL)("word timestamps are the same as Python's", () => {
  const cache = new Map<string, Promise<KiriASR>>();
  const asrFor = (setting: string, endpointing = false): Promise<KiriASR> => {
    const key = `${setting}/${endpointing}`;
    let p = cache.get(key);
    if (!p) cache.set(key, (p = loadAsr(setting, { endpointing })));
    return p;
  };
  afterAll(async () => {
    for (const p of cache.values()) await (await p).release();
  });

  for (const setting of ["greedy_fp32", "beam_fp32"]) {
    it(`${setting}: tokens, their times and the words of ${ref.clips.length} clips`, async () => {
      const asr = await asrFor(setting);
      for (const clip of ref.clips) {
        const want = clip.out[setting];
        const { samples, sampleRate } = readWav(clip.file);
        const result = await asr.transcribe(samples, { sampleRate, words: true });
        expect(result.text, clip.file).toBe(want.text);
        expect(result.segments[0]!.tokens.map(([p, t]) => [p, Math.round(t * 100) / 100]), clip.file).toEqual(want.tokens);
        expectSameWords(result.words!, want.words, clip.file);
        expect(result.words!.map((w) => w.text).join("")).toBe(result.text.replace(/\s/g, ""));
        expect(await asr.wordsOf(result.segments)).toEqual(result.words);
      }
    });
  }

  it("a live stream with pauses: words count from the stream start and are readable while audio arrives", async () => {
    const fx = ref.endpointing;
    const asr = await asrFor("greedy_fp32", true);
    const a = readWav(fx.files[0]);
    const b = readWav(fx.files[1]);
    const stream = asr.createStream();
    let seenLive = 0;
    for (const x of [a.samples, new Float32Array(fx.silence_seconds * a.sampleRate), b.samples]) {
      for (let i = 0; i < x.length; i += fx.chunk_samples) {
        await stream.feed(x.subarray(i, i + fx.chunk_samples), a.sampleRate);
        if (i % (fx.chunk_samples * 20) === 0) {
          const live = await stream.words();
          seenLive = Math.max(seenLive, live.length);
          for (const w of live) expect(w.end).toBeLessThanOrEqual(stream.duration + 1e-6);
        }
      }
    }
    expect(await stream.finish()).toBe(fx.text);
    expect(seenLive).toBeGreaterThan(0);
    expect(stream.segments.map((s) => [Math.round(s.start * 100) / 100, Math.round(s.end * 100) / 100, s.text])).toEqual(fx.segments);
    expectSameWords(await stream.words(), fx.words, "stream");
  });

  it("wordSplitter: false leaves Khmer whole between spaces", async () => {
    const asr = await loadAsr("greedy_fp32", { wordSplitter: false });
    const { samples, sampleRate } = readWav(ref.clips[0].file);
    const result = await asr.transcribe(samples, { sampleRate, words: true });
    expect(result.words!.map((w) => w.text)).toEqual(result.text.split(/\s+/).flatMap((p: string) => p.match(/[ក-៿\p{P}\p{S}]+|[^ក-៿]+/gu) ?? []));
    await asr.release();
  });
});
