import { describe, expect, it } from "vitest";
import { Resampler } from "../src/index.js";
import { maxAbsDiff, readF32, readWav, reference } from "./helpers.js";

function run(rateIn: number, rateOut: number, x: Float32Array, sizes: number[]): Float32Array {
  const r = new Resampler(rateIn, rateOut);
  const parts: Float32Array[] = [];
  for (let i = 0, k = 0; i < x.length; k++) {
    const n = sizes[k % sizes.length]!;
    parts.push(r.feed(x.subarray(i, i + n)));
    i += n;
  }
  parts.push(r.flush());
  const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

describe("resampler", () => {
  for (const fx of reference.resample) {
    it(`${fx.rate_in} -> ${fx.rate_out} Hz matches Python`, () => {
      const x = readWav(fx.file).samples.subarray(0, fx.n_in);
      const want = readF32(fx.bin);
      expect(new Resampler(fx.rate_in, fx.rate_out).half).toBe(fx.half);
      const got = run(fx.rate_in, fx.rate_out, x, [x.length]);
      expect(got.length).toBe(fx.n_out);
      let same = 0;
      for (let i = 0; i < got.length; i++) if (got[i] === want[i]) same++;
      const diff = maxAbsDiff(got, want);
      console.log(`resample ${fx.rate_in}->${fx.rate_out}: ${got.length} samples, ${same} bit-identical, max abs diff ${diff.toExponential(3)}`);
      expect(diff).toBeLessThan(1e-7);
      // fed in pieces: the same samples
      for (const sizes of [[1], [160], [4410, 1, 37], [1024]]) {
        expect(run(fx.rate_in, fx.rate_out, x, sizes)).toEqual(got);
      }
    });
  }
});
