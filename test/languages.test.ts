/** The other languages: finding their models, and their output against the Python package. */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  availableLanguages, buildWords, cer, KiriASR, languageCode, parseWav, resolveLanguage, type Language, type Word,
} from "../src/index.js";
import { FIXTURES } from "./helpers.js";

/** A folder with the language folders en, zh and vn. */
const MODELS = process.env["KIRI_ASR_MODELS"] ?? "/Users/tmob/Desktop/ASR/models";
const REFERENCE = process.env["KIRI_ASR_LANGUAGE_REFERENCE"] ?? join(FIXTURES, "languages_reference.json");
const WAV = process.env["KIRI_ASR_LANGUAGE_WAV"] ?? join(FIXTURES, "wav");
const FOLDER: Record<string, string> = { en: "en", zh: "zh", vi: "vn" };

describe("languageCode", () => {
  it("takes codes and names", () => {
    expect(["vi", "VN", " Vietnamese "].map(languageCode)).toEqual(["vi", "vi", "vi"]);
    expect(["km", "kh", "en", "cn", "Chinese"].map(languageCode)).toEqual(["km", "km", "en", "zh", "zh"]);
    expect(() => languageCode("fr")).toThrow(/Unknown language "fr"/);
  });
});

describe("finding the model of a language", () => {
  const TOKENS = "<blk> 0\n▁a 1\n";
  /** Serves these files; everything else is a 404. */
  const serve = (files: Record<string, string>): string[] => {
    const asked: string[] = [];
    vi.stubGlobal("fetch", async (url: string | URL) => {
      asked.push(String(url));
      const body = files[String(url)];
      return body === undefined ? new Response("no", { status: 404 }) : new Response(body);
    });
    return asked;
  };
  afterEach(() => vi.unstubAllGlobals());
  const top = { "http://h/m/tokens.txt": TOKENS, "http://h/m/config.json": '{"languages": ["km", "en"]}' };

  it("prefers a language's own folder, and falls back to a top model that knows it", async () => {
    serve({ ...top, "http://h/m/vn/tokens.txt": TOKENS });
    expect(await resolveLanguage("http://h/m", "Vietnamese")).toEqual({ model: "http://h/m/vn/", language: "vi" });
    expect(await resolveLanguage("http://h/m", "en")).toEqual({ model: "http://h/m/", language: "en" });
    expect(await resolveLanguage("http://h/m", "km")).toEqual({ model: "http://h/m/", language: "km" });
    expect(await resolveLanguage("http://h/m/", null)).toEqual({ model: "http://h/m/", language: null });
    await expect(resolveLanguage("http://h/m", "zh")).rejects.toThrow("No Chinese model in http://h/m/ (it has: km, en)");
    expect(await availableLanguages("http://h/m")).toEqual(["vi"]);
  });

  it("uses Khmer when there are only language folders", async () => {
    serve({ "http://h/m/km/tokens.txt": TOKENS, "http://h/m/en/tokens.txt": TOKENS });
    expect(await resolveLanguage("http://h/m", undefined)).toEqual({ model: "http://h/m/km/", language: "km" });
    await expect(resolveLanguage("http://h/m", "zh")).rejects.toThrow("No Chinese model");
    expect(await availableLanguages("http://h/m")).toEqual(["km", "en"]);
  });

  it("does not take a server's catch-all page for a model, nor a failure for a missing language", async () => {
    vi.stubGlobal("fetch", async () => new Response("<!doctype html><p>Home 2\n"));
    await expect(resolveLanguage("http://h/m", "en")).rejects.toThrow("No English model");
    vi.stubGlobal("fetch", async () => new Response("", { status: 500 }));
    await expect(resolveLanguage("http://h/m", "en")).rejects.toThrow("HTTP 500");
  });
});

it("makes each Chinese character a word, with its punctuation", () => {
  const words = buildWords([["今天", 1], ["，", 1.04], ["GPT4", 1.4], ["好。", 1.8]], 0, 2);
  expect(words.map((w) => w.text)).toEqual(["今", "天，", "GPT4", "好。"]);
});

interface Case {
  language: Language; method: "greedy_search" | "modified_beam_search"; precision: "fp32" | "int8"; penalty: number; files: string[];
  hotwords?: string[]; endpointing?: boolean; text: string; segments: [number, number, string][]; tokens: [string, number][]; words: [string, number, number][];
}
const cases = JSON.parse(readFileSync(REFERENCE, "utf-8")) as Case[];
const read = (name: string): { x: Float32Array; sr: number } => {
  const wav = parseWav(new Uint8Array(readFileSync(join(WAV, name))))!;
  return { x: wav.channels[0]!, sr: wav.sampleRate };
};
const round2 = (x: number): number => Math.round(x * 100) / 100;

for (const language of ["en", "zh", "vi"] as const) {
  const dir = join(MODELS, FOLDER[language]!);
  const has = existsSync(join(dir, "encoder.onnx"));
  if (!has) console.warn(`No ${language} model in ${MODELS}: its tests are skipped. Set KIRI_ASR_MODELS.`);
  describe.skipIf(!has)(`${language} against Python`, () => {
    for (const method of ["greedy_search", "modified_beam_search"] as const) {
      for (const precision of ["fp32", "int8"] as const) {
        const mine = cases.filter((c) => c.language === language && c.method === method && c.precision === precision);
        if (!mine.length) continue;
        it(`${method} ${precision}: ${mine.length} decodes`, async () => {
          const ext = precision === "int8" ? ".int8.onnx" : ".onnx";
          const file = (name: string): Uint8Array => new Uint8Array(readFileSync(join(dir, name)));
          const model = {
            encoder: file(`encoder${ext}`), decoder: file(`decoder${ext}`), joiner: file(`joiner${ext}`),
            tokens: file("tokens.txt"), bpeModel: file("bpe.model"),
          };
          for (const endpointing of [false, true]) {
            const asr = await KiriASR.load({
              model, language, precision, decodingMethod: method, endpointing, blankPenalty: mine[0]!.penalty,
              khmerWords: new Uint8Array(readFileSync(join(FIXTURES, "..", "..", "src", "khmer_words.json.gz"))),
            });
            expect(asr.language).toBe(language);
            for (const c of mine.filter((m) => Boolean(m.endpointing) === endpointing)) {
              const stream = asr.createStream(c.hotwords ? { hotwords: c.hotwords, hotwordsScore: 6 } : {});
              const clips = c.files.map(read);
              if (endpointing) clips.splice(1, 0, { x: new Float32Array(2 * clips[0]!.sr), sr: clips[0]!.sr });
              for (const { x, sr } of clips) {
                const step = endpointing ? Math.trunc(sr / 10) : sr;
                for (let i = 0; i < x.length; i += step) await stream.feed(x.subarray(i, i + step), sr);
              }
              const what = `${c.files.join("+")}${c.hotwords ? " hotwords" : ""}`;
              const text = await stream.finish();
              if (precision === "int8") {                  // the quantised encoder differs a little: see int8.test.ts
                expect.soft(cer(c.text, text), what).toBeLessThan(5);
                continue;
              }
              expect.soft(text, what).toBe(c.text);
              expect.soft(stream.segments.map((s) => [round2(s.start), round2(s.end), s.text]), what).toEqual(c.segments);
              expect.soft(stream.segments.flatMap((s) => s.tokens.map(([p, t]) => [p, round2(t)])), what).toEqual(c.tokens);
              const words = await stream.words();
              expect.soft(words.map((w: Word) => w.text), what).toEqual(c.words.map((w) => w[0]));
              words.forEach((w, i) => {
                expect.soft(Math.abs(w.start - c.words[i]![1]), what).toBeLessThan(0.0101);
                expect.soft(Math.abs(w.end - c.words[i]![2]), what).toBeLessThan(0.0101);
              });
            }
            await asr.release();
          }
        }, 300_000);
      }
    }
  });
}
