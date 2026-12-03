/** Radix-2 FFT of a real signal, written out by hand (no DSP library). */
export class RealFFT {
    size;
    cos;
    sin;
    rev;
    re;
    im;
    /** size: transform length, a power of two. */
    constructor(size) {
        if (size < 2 || (size & (size - 1)) !== 0)
            throw new Error(`FFT size must be a power of two, got ${size}`);
        this.size = size;
        this.cos = new Float64Array(size / 2);
        this.sin = new Float64Array(size / 2);
        for (let i = 0; i < size / 2; i++) {
            const a = (-2 * Math.PI * i) / size;
            this.cos[i] = Math.cos(a);
            this.sin[i] = Math.sin(a);
        }
        const bits = Math.log2(size);
        this.rev = new Uint32Array(size);
        for (let i = 0; i < size; i++) {
            let r = 0;
            for (let b = 0; b < bits; b++)
                r |= ((i >> b) & 1) << (bits - 1 - b);
            this.rev[i] = r;
        }
        this.re = new Float64Array(size);
        this.im = new Float64Array(size);
    }
    /**
     * Power spectrum |X[k]|^2 for k = 0 .. out.length-1 (at most size/2 + 1 bins).
     * `input` may be shorter than the transform; it is zero-padded.
     */
    power(input, out) {
        const n = this.size;
        const { re, im, rev, cos, sin } = this;
        const len = Math.min(input.length, n);
        re.fill(0);
        im.fill(0);
        for (let i = 0; i < len; i++)
            re[rev[i]] = input[i];
        for (let half = 1; half < n; half <<= 1) {
            const step = n / (half << 1);
            for (let start = 0; start < n; start += half << 1) {
                for (let j = 0, k = 0; j < half; j++, k += step) {
                    const a = start + j;
                    const b = a + half;
                    const wr = cos[k];
                    const wi = sin[k];
                    const xr = re[b] * wr - im[b] * wi;
                    const xi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] = re[a] + xr;
                    im[a] = im[a] + xi;
                }
            }
        }
        for (let k = 0; k < out.length; k++)
            out[k] = re[k] * re[k] + im[k] * im[k];
    }
}
//# sourceMappingURL=fft.js.map