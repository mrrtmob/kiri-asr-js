/**
 * Streaming sample-rate conversion (band-limited, windowed-sinc).
 *
 * Same design as Kaldi's LinearResample: a low-pass at 99 % of the lower Nyquist frequency,
 * Hann-windowed, 6 zero crossings each side. Audio can be fed in pieces of any size.
 */
const ZEROS = 6;
/**
 * Sum of a[0..n) in the order numpy uses (pairwise, eight running sums), so the result
 * is the same double as the Python package computes.
 */
function pairwiseSum(a, start, n) {
    if (n < 8) {
        let res = 0;
        for (let i = 0; i < n; i++)
            res += a[start + i];
        return res;
    }
    if (n <= 128) {
        let r0 = a[start], r1 = a[start + 1], r2 = a[start + 2], r3 = a[start + 3];
        let r4 = a[start + 4], r5 = a[start + 5], r6 = a[start + 6], r7 = a[start + 7];
        let i = 8;
        for (; i < n - (n % 8); i += 8) {
            const p = start + i;
            r0 += a[p];
            r1 += a[p + 1];
            r2 += a[p + 2];
            r3 += a[p + 3];
            r4 += a[p + 4];
            r5 += a[p + 5];
            r6 += a[p + 6];
            r7 += a[p + 7];
        }
        let res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; i++)
            res += a[start + i];
        return res;
    }
    let n2 = Math.floor(n / 2);
    n2 -= n2 % 8;
    return pairwiseSum(a, start, n2) + pairwiseSum(a, start + n2, n - n2);
}
export class Resampler {
    rateIn;
    rateOut;
    cutoff;
    /** Filter half-width in seconds. */
    width;
    /** Filter half-width in input samples. */
    half;
    buf = new Float32Array(0); // input samples not yet fully used
    bufLen = 0;
    bufStart = 0; // index of buf[0] in the whole input
    nIn = 0; // input samples received
    nOut = 0; // output samples produced
    terms;
    constructor(rateIn, rateOut) {
        this.rateIn = Math.trunc(rateIn);
        this.rateOut = Math.trunc(rateOut);
        if (!(this.rateIn > 0) || !(this.rateOut > 0))
            throw new Error(`invalid sample rates ${rateIn} -> ${rateOut}`);
        this.cutoff = 0.99 * 0.5 * Math.min(this.rateIn, this.rateOut);
        this.width = ZEROS / (2.0 * this.cutoff);
        this.half = Math.ceil(this.width * this.rateIn);
        this.terms = new Float64Array(2 * this.half + 2);
    }
    /** Output samples [nOut, lastOut). */
    produce(lastOut) {
        if (lastOut <= this.nOut)
            return new Float32Array(0);
        const { rateIn, rateOut, cutoff, width, half, terms, buf, bufLen, bufStart } = this;
        const out = new Float32Array(lastOut - this.nOut);
        const taps = terms.length;
        for (let k = this.nOut, o = 0; k < lastOut; k++, o++) {
            const t = k / rateOut;
            const centre = Math.floor(t * rateIn);
            for (let j = 0; j < taps; j++) {
                const idx = centre - half + j; // input index, whole-stream numbering
                const rel = idx - bufStart;
                if (rel < 0 || rel >= bufLen) { // outside the audio counts as silence
                    terms[j] = 0;
                    continue;
                }
                const dt = t - idx / rateIn;
                if (Math.abs(dt) >= width) {
                    terms[j] = 0;
                    continue;
                }
                const a = 2.0 * cutoff * dt;
                const y = Math.PI * (a === 0 ? 1.0e-20 : a);
                let w = 2.0 * cutoff * (Math.sin(y) / y);
                w *= 0.5 * (1.0 + Math.cos((Math.PI * dt) / width));
                terms[j] = buf[rel] * (w / rateIn);
            }
            out[o] = pairwiseSum(terms, 0, taps);
        }
        this.nOut = lastOut;
        const keepFrom = Math.floor((this.nOut / rateOut) * rateIn) - half - 1;
        const drop = Math.max(0, Math.min(keepFrom - bufStart, bufLen));
        if (drop) {
            this.buf.copyWithin(0, drop, bufLen);
            this.bufLen -= drop;
            this.bufStart += drop;
        }
        return out;
    }
    /** Add input samples; returns the output samples that are final so far. */
    feed(samples) {
        if (this.bufLen + samples.length > this.buf.length) {
            const bigger = new Float32Array(Math.max(2 * this.buf.length, this.bufLen + samples.length));
            bigger.set(this.buf.subarray(0, this.bufLen));
            this.buf = bigger;
        }
        this.buf.set(samples, this.bufLen);
        this.bufLen += samples.length;
        this.nIn += samples.length;
        // an output sample is final once every input sample its filter touches has arrived
        const ready = Math.floor(((this.nIn - this.half - 2) * this.rateOut) / this.rateIn);
        return this.produce(Math.max(ready, this.nOut));
    }
    /** The remaining output samples, once no more input will come. */
    flush() {
        return this.produce(Math.floor((this.nIn * this.rateOut) / this.rateIn));
    }
}
//# sourceMappingURL=resample.js.map