/**
 * Streaming sample-rate conversion (band-limited, windowed-sinc).
 *
 * Same design as Kaldi's LinearResample: a low-pass at 99 % of the lower Nyquist frequency,
 * Hann-windowed, 6 zero crossings each side. Audio can be fed in pieces of any size.
 */
export declare class Resampler {
    readonly rateIn: number;
    readonly rateOut: number;
    readonly cutoff: number;
    /** Filter half-width in seconds. */
    readonly width: number;
    /** Filter half-width in input samples. */
    readonly half: number;
    private buf;
    private bufLen;
    private bufStart;
    private nIn;
    private nOut;
    private readonly terms;
    constructor(rateIn: number, rateOut: number);
    /** Output samples [nOut, lastOut). */
    private produce;
    /** Add input samples; returns the output samples that are final so far. */
    feed(samples: ArrayLike<number>): Float32Array;
    /** The remaining output samples, once no more input will come. */
    flush(): Float32Array;
}
//# sourceMappingURL=resample.d.ts.map