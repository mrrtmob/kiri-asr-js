/**
 * Streaming 80-dim log-mel filterbank features.
 *
 * The same recipe as Kaldi's "fbank" with the settings the model was trained on:
 * 16 kHz, 25 ms Povey window every 10 ms, DC removal, pre-emphasis 0.97, 512-point FFT,
 * power spectrum, 80 triangular mel filters from 20 Hz to 7600 Hz, natural log.
 * Frames are centred (Kaldi's snip_edges=false): the signal is mirrored at both ends.
 */
import { RealFFT } from "./fft.js";
export const SAMPLE_RATE = 16000;
export const WIN = 400;
export const SHIFT = 160;
export const NFFT = 512;
export const NUM_MEL = 80;
const EPS = 1.1920928955078125e-7; // float32 epsilon
const PREEMPH = Math.fround(0.97);
const FIRST = Math.fround(1 - 0.97);
const f32 = Math.fround;
const mel = (f) => 1127.0 * Math.log(1.0 + f / 700.0);
function melBanks() {
    const low = mel(20.0);
    const high = mel(SAMPLE_RATE / 2 - 400.0);
    const delta = (high - low) / (NUM_MEL + 1);
    const bins = NFFT / 2;
    const banks = [];
    for (let m = 0; m < NUM_MEL; m++) {
        const left = low + m * delta;
        const centre = left + delta;
        const right = left + 2 * delta;
        const row = new Float32Array(bins);
        let first = bins;
        let last = -1;
        for (let k = 0; k < bins; k++) {
            const x = mel(k * (SAMPLE_RATE / NFFT));
            if (x <= left || x >= right)
                continue;
            row[k] = x <= centre ? (x - left) / (centre - left) : (right - x) / (right - centre);
            if (k < first)
                first = k;
            last = k;
        }
        banks.push(last < 0 ? { start: 0, weights: new Float32Array(0) } : { start: first, weights: row.slice(first, last + 1) });
    }
    return banks;
}
function poveyWindow() {
    const w = new Float32Array(WIN);
    for (let i = 0; i < WIN; i++)
        w[i] = Math.pow(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1)), 0.85);
    return w;
}
const BANKS = melBanks();
const WINDOW = poveyWindow();
/** Feed 16 kHz samples in pieces; get the feature frames that are final so far. */
export class OnlineFbank {
    // samples of the current utterance that a later frame can still read
    buf = new Float32Array(SAMPLE_RATE);
    bufStart = 0; // index of buf[0] in the whole signal
    length = 0; // samples received
    done = 0; // frames already returned
    fft = new RealFFT(NFFT);
    frame = new Float32Array(WIN);
    spectrum = new Float64Array(NFFT / 2);
    /** Number of samples received so far. */
    get numSamples() {
        return this.length;
    }
    compute(upto) {
        if (upto <= this.done)
            return new Float32Array(0);
        const n = this.length;
        const out = new Float32Array((upto - this.done) * NUM_MEL);
        const { frame, spectrum, buf, bufStart } = this;
        let o = 0;
        for (let f = this.done; f < upto; f++) {
            const start = f * SHIFT + SHIFT / 2 - WIN / 2;
            // mirror indices that fall before 0 or after n-1 back into the signal
            let sum = 0;
            for (let j = 0; j < WIN; j++) {
                let idx = start + j;
                if (idx < 0)
                    idx = -idx - 1;
                if (idx >= n)
                    idx = 2 * n - 1 - idx;
                if (idx < 0)
                    idx = 0;
                else if (idx > n - 1)
                    idx = n - 1;
                const v = buf[idx - bufStart];
                frame[j] = v;
                sum += v;
            }
            const mean = f32(sum / WIN);
            // remove DC, pre-emphasis, window
            let prev = f32(frame[0] - mean);
            frame[0] = f32(f32(prev * FIRST) * WINDOW[0]);
            for (let j = 1; j < WIN; j++) {
                const cur = f32(frame[j] - mean);
                frame[j] = f32(f32(cur - f32(PREEMPH * prev)) * WINDOW[j]);
                prev = cur;
            }
            this.fft.power(frame, spectrum);
            for (let k = 0; k < spectrum.length; k++)
                spectrum[k] = f32(spectrum[k]);
            for (let m = 0; m < NUM_MEL; m++) {
                const { start: s, weights } = BANKS[m];
                let e = 0;
                for (let k = 0; k < weights.length; k++)
                    e += spectrum[s + k] * weights[k];
                out[o++] = Math.log(Math.max(f32(e), EPS));
            }
        }
        this.done = upto;
        // drop samples no later frame reads: frame f starts at f*SHIFT + SHIFT/2 - WIN/2
        const keepFrom = Math.max(0, this.done * SHIFT + SHIFT / 2 - WIN / 2);
        if (keepFrom > this.bufStart) {
            this.buf.copyWithin(0, keepFrom - this.bufStart, n - this.bufStart);
            this.bufStart = keepFrom;
        }
        return out;
    }
    /** Add samples; returns the new final frames as a flat array of length frames * 80. */
    feed(samples) {
        const used = this.length - this.bufStart;
        if (used + samples.length > this.buf.length) {
            const bigger = new Float32Array(Math.max(2 * this.buf.length, used + samples.length));
            bigger.set(this.buf.subarray(0, used));
            this.buf = bigger;
        }
        this.buf.set(samples, used);
        this.length += samples.length;
        // frame f reads samples up to f*SHIFT + SHIFT/2 + WIN/2; it is final once they exist
        const ready = Math.floor((this.length - (SHIFT / 2 + WIN / 2)) / SHIFT) + 1;
        return this.compute(Math.max(ready, this.done));
    }
    /** The remaining frames, with the end of the signal mirrored. */
    flush() {
        if (this.length === 0)
            return new Float32Array(0);
        return this.compute(Math.floor((this.length + SHIFT / 2) / SHIFT));
    }
}
/** Features of a whole 16 kHz signal at once: a flat array of length frames * 80. */
export function fbank(samples) {
    const f = new OnlineFbank();
    const a = f.feed(samples);
    const b = f.flush();
    const out = new Float32Array(a.length + b.length);
    out.set(a);
    out.set(b, a.length);
    return out;
}
//# sourceMappingURL=features.js.map