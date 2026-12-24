/**
 * KiriASR in a Web Worker: the same calls as KiriASR, but the model runs off the main
 * thread, so the page stays responsive while audio is decoded.
 */
import { type AudioInput } from "./audio.js";
import type { DownloadProgress } from "./loader.js";
import type { Language } from "./languages.js";
import type { Result, Segment, StreamOptions, TranscribeOptions } from "./recognizer.js";
import type { Word } from "./words.js";
import type { Reply, Request, WorkerLoadOptions } from "./worker-protocol.js";
export interface KiriASRWorkerOptions extends WorkerLoadOptions {
    /**
     * The worker to use, or the URL of the worker script (dist/worker.js, or
     * dist/browser/worker.js for the bundled build). Left out: "./worker.js" next to this file.
     */
    worker?: Worker | URL | string;
    /** Called while the model files download. */
    onProgress?: (p: DownloadProgress) => void;
}
type Send = Request extends infer R ? (R extends {
    id: number;
} ? Omit<R, "id"> : never) : never;
/** A live recognition stream that is decoded in the worker. */
export declare class WorkerStream {
    private readonly owner;
    private readonly id;
    /** Hotwords with characters the model cannot write. */
    readonly skippedHotwords: string[];
    private state;
    /** Use KiriASRWorker.createStream(). */
    constructor(owner: KiriASRWorker, id: number, 
    /** Hotwords with characters the model cannot write. */
    skippedHotwords: string[]);
    /** Add audio; resolves to the transcript so far. */
    feed(samples: AudioInput, sampleRate?: number): Promise<string>;
    /** Signal end of audio and resolve to the final transcript. */
    finish(): Promise<string>;
    /** Drops the stream in the worker: one that will not be finished, or a finished one whose words are no longer needed. */
    close(): Promise<void>;
    /**
     * Every word so far with its start and end time in seconds. Also works after finish(),
     * for the last few streams that were finished (the worker keeps 8).
     */
    words(): Promise<Word[]>;
    /** The values below are those of the last feed() or finish() that resolved. */
    get text(): string;
    get partial(): string;
    /** `tokens` of a segment are filled in once the stream is finished. */
    get segments(): Segment[];
    get duration(): number;
    get isFinished(): boolean;
}
export declare class KiriASRWorker {
    private readonly worker;
    private readonly ownWorker;
    readonly sampleRate = 16000;
    private readonly pending;
    private nextId;
    private info;
    private constructor();
    /** Starts the worker, downloads the model in it and creates the recogniser. */
    static load(options?: KiriASRWorkerOptions): Promise<KiriASRWorker>;
    private static start;
    /** @internal */
    call(message: Send, event?: (r: Reply) => void, transfer?: Transferable[]): Promise<unknown>;
    /** The model's language; see KiriASR.language. */
    get language(): Language | null;
    /** What stands between two segments: nothing in Chinese, a space in the other languages. */
    get separator(): string;
    get decodingMethod(): string;
    get endpointing(): boolean;
    get hotwordsScore(): number;
    get hotwords(): [string, number][];
    get skippedHotwords(): string[];
    /** A new live stream; see KiriASR.createStream(). */
    createStream(options?: StreamOptions): Promise<WorkerStream>;
    /**
     * Transcribe an audio file (File, Blob or ArrayBuffer; decoded on the page) or an array
     * of samples together with `sampleRate`.
     */
    transcribe(audio: AudioInput | Blob | ArrayBuffer, options?: TranscribeOptions): Promise<Result>;
    /** Frees the model and stops the worker (if this object started it). */
    terminate(): void;
}
export {};
//# sourceMappingURL=worker-client.d.ts.map