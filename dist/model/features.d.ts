export declare const SAMPLE_RATE = 16000;
export declare const WIN = 400;
export declare const SHIFT = 160;
export declare const NFFT = 512;
export declare const NUM_MEL = 80;
/** Feed 16 kHz samples in pieces; get the feature frames that are final so far. */
export declare class OnlineFbank {
    private buf;
    private bufStart;
    private length;
    private done;
    private readonly fft;
    private readonly frame;
    private readonly spectrum;
    /** Number of samples received so far. */
    get numSamples(): number;
    private compute;
    /** Add samples; returns the new final frames as a flat array of length frames * 80. */
    feed(samples: ArrayLike<number>): Float32Array;
    /** The remaining frames, with the end of the signal mirrored. */
    flush(): Float32Array;
}
/** Features of a whole 16 kHz signal at once: a flat array of length frames * 80. */
export declare function fbank(samples: ArrayLike<number>): Float32Array;
//# sourceMappingURL=features.d.ts.map