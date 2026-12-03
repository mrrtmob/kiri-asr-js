/**
 * The quantised (int8) model.
 *
 * Its text is NOT always the same as Python's, and the cause is not in this library:
 *
 * 1. The int8 encoder quantises its activations at run time (DynamicQuantizeLinear, 200 of
 *    them, each followed by MatMulInteger). Rounding to 8 bits turns a difference in the
 *    last bit of a float into a whole quantisation step now and then.
 * 2. onnxruntime's WebAssembly build does not compute these operators to the same bits as
 *    the native build Python uses: for one identical input chunk the encoder outputs differ
 *    by up to 0.09 (int8) against 3e-6 (fp32).
 * 3. This library's features differ from Python's by at most one float32 step (1e-6), which
 *    the fp32 model does not notice and the int8 model sometimes does.
 *
 * So two things are tested here. The decoding itself is exact: given Python's own feature
 * values and the native onnxruntime (onnxruntime-node, a dev dependency), the text is the
 * same as Python's on the very clips that differ in WASM. And in WASM the int8 text stays
 * close to Python's: a few characters on a few clips.
 */
import * as native from "onnxruntime-node";
import { describe, expect, it } from "vitest";
import { cer, NUM_MEL, Recognizer, type OrtRuntime } from "../src/index.js";
import { HAS_MODEL, loadAsr, modelFile, readF32, readWav, reference } from "./helpers.js";

const INT8 = Object.keys(reference.settings).filter((k) => reference.settings[k].precision === "int8");

describe.skipIf(!HAS_MODEL)("int8 model", () => {
  for (const setting of INT8) {
    it(`${setting}: decoding is exact (Python's features, native onnxruntime)`, async () => {
      const s = reference.settings[setting];
      const rec = await Recognizer.create({
        ort: native as unknown as OrtRuntime,
        encoder: modelFile("encoder.int8.onnx"), decoder: modelFile("decoder.int8.onnx"), joiner: modelFile("joiner.int8.onnx"),
        tokens: new TextDecoder().decode(modelFile("tokens.txt")),
        decodingMethod: s.decoding_method, blankPenalty: s.blank_penalty,
      });
      for (const fx of reference.stream_features) {
        const feats = readF32(fx.bin);
        expect(feats.length).toBe(fx.frames * NUM_MEL);
        const stream = rec.createStream();
        for (let i = 0; i < feats.length; i += NUM_MEL) stream.frames.push(feats.subarray(i, i + NUM_MEL));
        while (rec.isReady(stream)) await rec.decodeStream(stream);
        const want = reference.clips.find((c: { file: string }) => c.file === fx.file).out[setting];
        expect(rec.getResult(stream), fx.file).toBe(want);
      }
      await rec.release();
    });

    it(`${setting}: in WASM the text stays close to Python's`, async () => {
      const asr = await loadAsr(setting);
      const different: string[] = [];
      for (const clip of reference.clips) {
        const { samples, sampleRate } = readWav(clip.file);
        const text = (await asr.transcribe(samples, { sampleRate })).text;
        if (text === clip.out[setting]) continue;
        const distance = cer(clip.out[setting], text);
        different.push(`${clip.file} (${distance.toFixed(1)} % of characters)`);
        expect(distance, `${clip.file}: ${text}`).toBeLessThan(10);
      }
      await asr.release();
      console.log(`${setting}: ${reference.clips.length - different.length}/${reference.clips.length} clips identical in WASM; different: ${different.join(", ") || "none"}`);
      expect(different.length).toBeLessThanOrEqual(reference.clips.length / 4);
    });
  }
});
