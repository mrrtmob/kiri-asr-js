import { describe, expect, it } from "vitest";
import { fbank, NUM_MEL, OnlineFbank } from "../src/index.js";
import { maxAbsDiff, readF32, readWav, reference } from "./helpers.js";

// Measured: at most 1e-6 (one float32 step of a log-mel value around 8) on the fixture clips.
const TOLERANCE = 1e-5;

function chunked(samples: Float32Array, sizes: number[]): Float32Array {
  const f = new OnlineFbank();
  const parts: Float32Array[] = [];
  for (let i = 0, k = 0; i < samples.length; k++) {
    const n = sizes[k % sizes.length]!;
    parts.push(f.feed(samples.subarray(i, i + n)));
    i += n;
  }
  parts.push(f.flush());
  const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

describe("fbank features", () => {
  for (const fx of reference.features) {
    it(`matches Python on ${fx.file}`, () => {
      const { samples } = readWav(fx.file);
      const want = readF32(fx.bin);
      const got = fbank(samples);
      expect(got.length).toBe(fx.frames * NUM_MEL);
      expect(want.length).toBe(got.length);
      const diff = maxAbsDiff(got, want);
      let sum = 0;
      for (let i = 0; i < got.length; i++) sum += Math.abs(got[i]! - want[i]!);
      console.log(`fbank ${fx.file}: ${fx.frames} frames, max abs diff ${diff.toExponential(3)}, mean abs diff ${(sum / got.length).toExponential(3)}`);
      expect(diff).toBeLessThan(TOLERANCE);
    });

    it(`gives the same frames however ${fx.file} is cut into pieces`, () => {
      const { samples } = readWav(fx.file);
      const whole = fbank(samples);
      for (const sizes of [[1600], [160], [1], [7, 401, 13, 4000], [399, 1, 159, 161], [16000, 3]]) {
        if (sizes.length === 1 && sizes[0] === 1 && samples.length > 40000) {
          expect(chunked(samples.subarray(0, 40000), sizes)).toEqual(fbank(samples.subarray(0, 40000)));
        } else {
          expect(chunked(samples, sizes)).toEqual(whole);
        }
      }
      expect(maxAbsDiff(whole, readF32(fx.bin))).toBeLessThan(TOLERANCE);
    });
  }

  it("handles a signal shorter than one window, and an empty one", () => {
    const fx = reference.features_short;
    const samples = readWav(fx.file).samples.subarray(fx.from, fx.to);
    const got = fbank(samples);
    expect(got.length).toBe(fx.frames * NUM_MEL);
    expect(maxAbsDiff(got, readF32(fx.bin))).toBeLessThan(TOLERANCE);
    expect(fbank(new Float32Array(0)).length).toBe(0);
    const f = new OnlineFbank();
    expect(f.flush().length).toBe(0);
  });
});
