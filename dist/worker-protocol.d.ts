/** Messages between the page (worker-client.ts) and the recognition worker (worker.ts). */
import type { DownloadProgress } from "./loader.js";
import type { Language } from "./languages.js";
import type { KiriASROptions, Result, Segment, StreamOptions } from "./recognizer.js";
/** The options that can cross to a worker (no callbacks, no runtime objects). */
export type WorkerLoadOptions = Omit<KiriASROptions, "onProgress" | "ort" | "wordSplitter"> & {
    /** `false` switches the Khmer word splitter off. A function cannot be sent to a worker. */
    wordSplitter?: false | null;
};
export interface StreamState {
    text: string;
    partial: string;
    segments: Segment[];
    duration: number;
    finished: boolean;
}
export interface LoadedInfo {
    language: Language | null;
    separator: string;
    decodingMethod: KiriASROptions["decodingMethod"] & string;
    endpointing: boolean;
    hotwordsScore: number;
    hotwords: [string, number][];
    skippedHotwords: string[];
}
export type Request = {
    id: number;
    op: "load";
    options: WorkerLoadOptions;
    progress: boolean;
} | {
    id: number;
    op: "createStream";
    options: StreamOptions;
} | {
    id: number;
    op: "feed";
    stream: number;
    samples: Float32Array;
    sampleRate: number;
} | {
    id: number;
    op: "finish";
    stream: number;
} | {
    id: number;
    op: "closeStream";
    stream: number;
} | {
    id: number;
    op: "words";
    stream: number;
} | {
    id: number;
    op: "transcribe";
    samples: Float32Array;
    sampleRate: number;
    chunkSeconds?: number | undefined;
    partials: boolean;
    words: boolean;
} | {
    id: number;
    op: "release";
};
export type Reply = {
    id: number;
    ok: true;
    result: unknown;
} | {
    id: number;
    ok: false;
    error: string;
} | {
    id: number;
    event: "progress";
    progress: DownloadProgress;
} | {
    id: number;
    event: "partial";
    text: string;
};
export type { Result };
//# sourceMappingURL=worker-protocol.d.ts.map