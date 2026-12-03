export interface DecodedAudio {
    /** Mono samples in [-1, 1]. */
    samples: Float32Array;
    sampleRate: number;
}
export type Samples = Float32Array | Float64Array | Int8Array | Int16Array | Int32Array | Uint8Array | Uint16Array | Uint32Array | readonly number[];
/** Samples of one channel, or a list of channels (as an AudioBuffer has them). */
export type AudioInput = Samples | readonly Samples[];
/** Float in [-1, 1] or integer PCM, one channel or a list of channels -> mono float32. */
export declare function toMonoFloat32(samples: AudioInput): Float32Array;
/**
 * Reads a WAV file (PCM 8/16/24/32-bit or float 32/64-bit). Returns null if the bytes are
 * not a WAV file or use a codec this reader does not know.
 */
export declare function parseWav(bytes: ArrayBuffer | Uint8Array): {
    sampleRate: number;
    channels: Float32Array[];
} | null;
/**
 * Decodes an audio file to mono float32. WAV keeps its own sample rate; other formats are
 * decoded by the browser, which also resamples them to `sampleRate` (16 kHz by default).
 */
export declare function decodeAudio(input: Blob | ArrayBuffer | ArrayBufferView, options?: {
    sampleRate?: number;
}): Promise<DecodedAudio>;
//# sourceMappingURL=audio.d.ts.map