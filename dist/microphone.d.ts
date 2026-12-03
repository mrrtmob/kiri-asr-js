/**
 * Live audio in the browser: capture from a microphone (or any Web Audio node) and feed
 * a recognition stream. This file uses the Web Audio API; the rest of the library does not.
 */
/** What the helpers need from a stream: both Stream and WorkerStream fit. */
export interface FeedableStream {
    feed(samples: Float32Array, sampleRate: number): Promise<string>;
    finish(): Promise<string>;
}
export interface CaptureOptions {
    /** Seconds of audio per block handed to the callback (default 0.1). */
    chunkSeconds?: number;
    /** URL of the capture worklet module, for pages whose CSP forbids blob: URLs. See `captureWorkletSource`. */
    workletUrl?: string;
    /** Use the older ScriptProcessorNode even where AudioWorklet exists. */
    forceScriptProcessor?: boolean;
}
export interface Capture {
    /** "worklet" (AudioWorklet, off the main thread) or "script-processor" (older browsers). */
    readonly mode: "worklet" | "script-processor";
    /** Stops capturing. Samples still on their way are delivered before the promise resolves. */
    stop(): Promise<void>;
}
/** The source of the AudioWorklet module, to host yourself and pass as `workletUrl`. */
export declare const captureWorkletSource: string;
/**
 * Calls `onSamples` with mono Float32Array blocks of everything that flows out of `source`,
 * at the sample rate of its audio context. Works with an AudioContext and with an
 * OfflineAudioContext.
 */
export declare function captureAudio(source: AudioNode, onSamples: (samples: Float32Array) => void, options?: CaptureOptions): Promise<Capture>;
/**
 * Feeds a stream from blocks that arrive faster or slower than they can be decoded: one
 * feed at a time, and blocks that pile up meanwhile are joined into the next one.
 */
export declare class FeedPump {
    private readonly stream;
    private readonly sampleRate;
    private readonly onPartial?;
    private readonly onError?;
    private pending;
    private running;
    private last;
    private failed;
    constructor(stream: FeedableStream, sampleRate: number, onPartial?: ((text: string) => void) | undefined, onError?: ((error: unknown) => void) | undefined);
    push(samples: Float32Array): void;
    private run;
    private report;
    /** Resolves when everything pushed so far has been decoded. */
    drain(): Promise<void>;
    /** Decodes what is left, finishes the stream and resolves to the final transcript. */
    finish(): Promise<string>;
}
export interface MicrophoneOptions extends CaptureOptions {
    /** Called with the transcript so far each time it changes. */
    onPartial?: (text: string) => void;
    /** Called if decoding fails while recording. */
    onError?: (error: unknown) => void;
    /** An audio stream to use instead of asking for the microphone (it is not stopped for you). */
    mediaStream?: MediaStream;
    /** An audio context to use instead of creating one (it is not closed for you). */
    audioContext?: AudioContext;
    /** Extra constraints for getUserMedia, e.g. { deviceId }. */
    constraints?: MediaTrackConstraints;
}
export interface MicrophoneSession {
    /** Sample rate of the captured audio (the recogniser resamples it to 16 kHz). */
    readonly sampleRate: number;
    readonly mode: Capture["mode"];
    readonly mediaStream: MediaStream;
    /** Stops recording, decodes what is left and resolves to the final transcript. */
    stop(): Promise<string>;
}
/**
 * Records from the microphone into `stream` (from `asr.createStream()`), reporting the
 * transcript as it grows. Must be called from a page served over HTTPS or from localhost,
 * and the first call should come from a click so the browser lets audio start.
 */
export declare function startMicrophone(stream: FeedableStream, options?: MicrophoneOptions): Promise<MicrophoneSession>;
//# sourceMappingURL=microphone.d.ts.map