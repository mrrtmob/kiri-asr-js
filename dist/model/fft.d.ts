/** Radix-2 FFT of a real signal, written out by hand (no DSP library). */
export declare class RealFFT {
    readonly size: number;
    private readonly cos;
    private readonly sin;
    private readonly rev;
    private readonly re;
    private readonly im;
    /** size: transform length, a power of two. */
    constructor(size: number);
    /**
     * Power spectrum |X[k]|^2 for k = 0 .. out.length-1 (at most size/2 + 1 bins).
     * `input` may be shorter than the transform; it is zero-padded.
     */
    power(input: ArrayLike<number>, out: Float64Array): void;
}
//# sourceMappingURL=fft.d.ts.map