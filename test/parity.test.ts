/**
 * The recogniser against the Python package: same audio, same settings, same text.
 * Runs the library as it is shipped, on onnxruntime-web's WASM backend (in Node).
 */
import { afterAll, describe, expect, it } from "vitest";
import type { KiriASR } from "../src/index.js";
import { HAS_MODEL, loadAsr, readInt16, readWav, reference } from "./helpers.js";

const cache = new Map<string, Promise<KiriASR>>();
const asrFor = (setting: string): Promise<KiriASR> => {
  let p = cache.get(setting);
  if (!p) cache.set(setting, (p = loadAsr(setting)));
  return p;
};
afterAll(async () => {
  for (const p of cache.values()) await (await p).release();
});

describe.skipIf(!HAS_MODEL)("final text is the same as Python's", () => {
  // full precision only: for the quantised model see int8.test.ts
  for (const setting of Object.keys(reference.settings).filter((k) => reference.settings[k].precision === "fp32")) {
    it(`${setting}: all ${reference.clips.length} clips`, async () => {
      const asr = await asrFor(setting);
      const different: { file: string; python: string; js: string }[] = [];
      let audio = 0;
      let elapsed = 0;
      for (const clip of reference.clips) {
        const { samples, sampleRate } = readWav(clip.file);
        const result = await asr.transcribe(samples, { sampleRate });
        expect(result.duration).toBe(clip.duration);
        audio += result.duration;
        elapsed += result.elapsed;
        if (result.text !== clip.out[setting]) different.push({ file: clip.file, python: clip.out[setting], js: result.text });
      }
      const line = `${setting}: ${reference.clips.length - different.length}/${reference.clips.length} clips identical, ` +
        `${audio.toFixed(1)} s audio in ${elapsed.toFixed(1)} s (RTF ${(elapsed / audio).toFixed(3)}, WASM, 1 thread, Node)`;
      console.log(line);
      expect(different).toEqual([]);
    });
  }
});

describe.skipIf(!HAS_MODEL)("streaming behaviour is the same as Python's", () => {
  for (const fx of reference.other_rates) {
    it(`a ${fx.rate} Hz file goes through the resampler to the same text`, async () => {
      const { samples, sampleRate } = readWav(fx.file);
      expect(sampleRate).toBe(fx.rate);
      expect(samples.length).toBe(fx.samples);
      for (const setting of Object.keys(fx.out)) {
        const result = await (await asrFor(setting)).transcribe(samples, { sampleRate });
        expect(result.text, setting).toBe(fx.out[setting]);
      }
    });
  }

  it("the transcript grows in the same steps when fed 0.1 s at a time", async () => {
    const fx = reference.partials;
    const asr = await asrFor(fx.setting);
    const { samples, sampleRate } = readWav(fx.file);
    const stream = asr.createStream();
    const texts: string[] = [];
    let last: string | null = null;
    for (let i = 0; i < samples.length; i += fx.chunk_samples) {
      const t = await stream.feed(samples.subarray(i, i + fx.chunk_samples), sampleRate);
      expect(t).toBe(stream.text);
      if (t !== last) texts.push((last = t));
    }
    const final = await stream.finish();
    if (final !== last) texts.push(final);
    expect(texts).toEqual(fx.texts);
    expect(stream.partial).toBe("");
    expect(stream.segments.map(({ start, end, text }) => ({ start, end, text }))).toEqual([{ start: 0, end: stream.duration, text: final }]);
    await expect(stream.feed(samples.subarray(0, 100), sampleRate)).rejects.toThrow(/finished/);

    // streamFile() and transcribe({ onPartial }) report the same steps
    const yielded: string[] = [];
    for await (const t of asr.streamFile(samples, { sampleRate })) yielded.push(t);
    expect(yielded).toEqual(fx.texts);
    const seen: string[] = [];
    const result = await asr.transcribe(samples, { sampleRate, chunkSeconds: 0.1, onPartial: (t) => seen.push(t) });
    expect(seen).toEqual(fx.texts);
    expect(result.text).toBe(final);
    expect(result.rtf).toBeCloseTo(result.elapsed / result.duration, 10);
  });

  it("takes 16-bit integer samples, a list of channels, and a WAV file as bytes", async () => {
    const asr = await asrFor(reference.int16_input.setting);
    const pcm = readInt16(reference.int16_input.file);
    expect((await asr.transcribe(pcm, { sampleRate: 16000 })).text).toBe(reference.int16_input.text);
    const left = readWav(reference.stereo_input.file).samples;
    const right = left.map((v) => reference.stereo_input.right_gain * v);
    expect((await asr.transcribe([left, right], { sampleRate: 16000 })).text).toBe(reference.stereo_input.text);
    const { readFileSync } = await import("node:fs");
    const { join } = await import("node:path");
    const { FIXTURES } = await import("./helpers.js");
    const bytes = readFileSync(join(FIXTURES, "wav", reference.int16_input.file));
    const file = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) as ArrayBuffer;
    expect((await asr.transcribe(file)).text).toBe(reference.int16_input.text);
    expect((await asr.transcribe(new Blob([file]))).text).toBe(reference.int16_input.text);
    await expect(asr.transcribe(left)).rejects.toThrow(/sampleRate is required/);
  });

  it("refuses a sample rate that changes within a stream", async () => {
    const asr = await asrFor("greedy_fp32");
    const stream = asr.createStream();
    await stream.feed(new Float32Array(800), 16000);
    await expect(stream.feed(new Float32Array(800), 8000)).rejects.toThrow(/Sample rate changed/);
    expect(await stream.finish()).toBe("");
    expect(stream.segments).toEqual([]);
  });

  for (const fx of reference.endpointing) {
    it(`endpointing (${fx.setting}, ${fx.endpoint_silence} s) cuts the same segments at the same times`, async () => {
      const a = readWav(fx.files[0]).samples;
      const b = readWav(fx.files[1]).samples;
      const joined = new Float32Array(a.length + Math.trunc(fx.gap_seconds * 16000) + b.length);
      joined.set(a);
      joined.set(b, joined.length - b.length);
      const asr = await loadAsr(fx.setting, { endpointing: true, endpointSilence: fx.endpoint_silence });
      const result = await asr.transcribe(joined, { sampleRate: 16000, chunkSeconds: fx.chunk_seconds });
      await asr.release();
      expect(result.text).toBe(fx.text);
      expect(result.duration).toBe(fx.duration);
      expect(result.segments.map(({ start, end, text }) => ({ start, end, text }))).toEqual(fx.segments);
    });
  }
});

describe.skipIf(!HAS_MODEL)("hotwords decode to the same text as Python", () => {
  const hot = reference.hotwords;

  it("recognisers created with hotwords", async () => {
    let changed = 0;
    for (const fx of hot.decodes) {
      const asr = await loadAsr("beam_bp1_fp32", { hotwords: fx.hotwords, hotwordsScore: fx.hotwords_score });
      expect(asr.skippedHotwords).toEqual(fx.skipped);
      const { samples, sampleRate } = readWav(fx.file);
      const text = (await asr.transcribe(samples, { sampleRate })).text;
      await asr.release();
      expect(text, `${fx.file} score ${fx.hotwords_score}`).toBe(fx.text);
      if (fx.text !== fx.plain) changed++;
    }
    console.log(`hotwords: ${hot.decodes.length}/${hot.decodes.length} decodes identical to Python; in ${changed} of them the hotwords change the text`);
    expect(changed).toBeGreaterThan(0);
  });

  it("hotwords of one stream: the recogniser's, none, its own", async () => {
    const fx = hot.per_stream;
    const asr = await loadAsr("beam_bp1_fp32", { hotwords: fx.hotwords, hotwordsScore: fx.hotwords_score });
    const { samples, sampleRate } = readWav(fx.file);
    const run = async (options?: Parameters<KiriASR["createStream"]>[0]): Promise<string> => {
      const s = asr.createStream(options);
      await s.feed(samples, sampleRate);
      return s.finish();
    };
    expect(await run()).toBe(fx.texts.default);
    expect(await run({ hotwords: [] })).toBe(fx.texts.off);
    expect(await run({ hotwords: fx.own, hotwordsScore: fx.own_score })).toBe(fx.texts.own);
    expect(await run({ hotwords: fx.own.join("\n"), hotwordsScore: fx.own_score })).toBe(fx.texts.own);
    await asr.release();
  });

  it("hotwords need beam search", async () => {
    await expect(loadAsr("greedy_fp32", { hotwords: ["គីរី"] })).rejects.toThrow(/modified_beam_search/);
    const asr = await asrFor("greedy_fp32");
    expect(() => asr.createStream({ hotwords: ["គីរី"] })).toThrow(/modified_beam_search/);
    expect(() => asr.createStream({ hotwords: [] })).not.toThrow();
  });
});
