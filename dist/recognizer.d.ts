import { type AudioInput } from "./audio.js";
import { Recognizer, type DecodingMethod, type OrtRuntime } from "./model/engine.js";
import { type ContextGraph } from "./model/hotwords.js";
import { type Language } from "./languages.js";
import { type DownloadProgress, type ModelFiles, type Precision } from "./loader.js";
import { type KhmerWordsSource, type WordSplitter } from "./khmer-words.js";
import { type Token, type Word } from "./words.js";
/** One endpoint-delimited stretch of speech (times in seconds from stream start). */
export interface Segment {
    start: number;
    end: number;
    text: string;
    /** Each piece of text with the second the model wrote it. Word timestamps are built from these. */
    tokens: Token[];
}
export interface Result {
    text: string;
    /** Seconds of audio. */
    duration: number;
    /** Seconds spent decoding. */
    elapsed: number;
    segments: Segment[];
    /** Real-time factor: processing time / audio duration. */
    rtf: number;
    /** Every word with its start and end time in seconds. Only with `transcribe(audio, { words: true })`. */
    words?: Word[];
}
/** Hotwords as a list, or as text with one hotword per line (`phrase :6` sets its own strength). */
export type Hotwords = Iterable<string> | string;
export interface KiriASROptions {
    /**
     * Where the model is. Left out: the default Kiri ASR model on the Hugging Face Hub.
     * A string or URL: a folder with encoder.onnx, decoder.onnx, joiner.onnx and tokens.txt
     * (and bpe.model). An object: each file as a URL or as bytes.
     */
    model?: string | URL | ModelFiles | null;
    /**
     * "km", "en", "zh" or "vi" (names such as "vn" or "Chinese" work too): which language's
     * model to use when `model` is a folder with one folder per language, as the default is.
     */
    language?: Language | (string & {}) | null;
    /** "fp32" (default) or "int8" (quantised: smaller and faster, slightly less exact). */
    precision?: Precision;
    /**
     * Threads for the neural network. 1 (default) works on any page. More needs a
     * cross-origin isolated page (COOP/COEP headers) and falls back to 1 without it.
     */
    numThreads?: number;
    /** "greedy_search" (default) or "modified_beam_search". */
    decodingMethod?: DecodingMethod;
    /** Split the transcript into segments at pauses (useful for long audio and live microphones). */
    endpointing?: boolean;
    /** Seconds of trailing silence that ends a segment (default 1.2). */
    endpointSilence?: number;
    /** Words and phrases to lean towards. Needs modified_beam_search. */
    hotwords?: Hotwords | null;
    /** Bonus a complete hotword earns, whatever its length (default 3; 6 is firm). */
    hotwordsScore?: number;
    /** Makes the model less eager to output "nothing" on a frame, so it drops fewer characters. 0 = off. */
    blankPenalty?: number;
    /**
     * For word timestamps: a function that splits Khmer text without spaces into a list of words.
     * Left out: the built-in splitter, whose data file (1.4 MB) is fetched the first time words
     * are asked for. `false`: none, so Khmer is split only at the spaces the model writes.
     */
    wordSplitter?: WordSplitter | false | null;
    /**
     * Where the built-in splitter's data is: a URL, or the bytes of khmer_words.json.gz.
     * Left out: the file that ships with this package, next to the script.
     */
    khmerWords?: KhmerWordsSource;
    /** Called while the model files download. */
    onProgress?: (p: DownloadProgress) => void;
    /** Passed to fetch() for the model files, e.g. headers for a private host. */
    fetchOptions?: RequestInit;
    /** Keep the downloaded model in the browser's Cache Storage (see FetchOptions.cache). */
    cache?: boolean | string;
    /**
     * Where onnxruntime-web's own files (ort-wasm-simd-threaded.wasm, .mjs) are served from:
     * a folder URL ending in "/". Left out: next to the script that contains onnxruntime-web.
     */
    wasmPaths?: string | {
        wasm?: string | URL;
        mjs?: string | URL;
    };
    /** Another onnxruntime package to run on (e.g. onnxruntime-node). Default: onnxruntime-web, WASM backend. */
    ort?: OrtRuntime;
}
export interface StreamOptions {
    /** This stream's own hotwords instead of the recogniser's; an empty list switches them off. */
    hotwords?: Hotwords | null;
    hotwordsScore?: number;
}
export interface TranscribeOptions {
    /** Required when `audio` is an array of samples. */
    sampleRate?: number;
    /** Seconds of audio decoded per step (default 1.0). */
    chunkSeconds?: number;
    /** Called with the transcript so far each time it changes. */
    onPartial?: (text: string) => void;
    /** Also return every word with its start and end time (`result.words`). */
    words?: boolean;
}
/** A live recognition stream. Feed audio as it arrives, read `text` any time. */
export declare class Stream {
    private readonly asr;
    /** Hotwords with characters the model cannot write. */
    readonly skippedHotwords: string[];
    private readonly rec;
    private readonly stream;
    private readonly closed;
    private fed;
    private segStart;
    private rate;
    private finished;
    private queue;
    /** Use KiriASR.createStream(). */
    constructor(asr: KiriASR, contextGraph?: ContextGraph | null, skippedHotwords?: readonly string[]);
    /** Calls on one stream run one after the other, in the order they were made. */
    private inOrder;
    /**
     * Add audio (float in [-1, 1] or integer PCM; one channel or a list of channels).
     * Any sample rate works, but it must stay the same for the whole stream.
     * Resolves to the transcript so far.
     */
    feed(samples: AudioInput, sampleRate?: number): Promise<string>;
    private decode;
    private closeSegment;
    /** Text of the segment currently being spoken. */
    get partial(): string;
    /** Segments closed so far (only grows when endpointing is on, or after finish()). */
    get segments(): Segment[];
    /**
     * Every word so far with its start and end time in seconds (estimates, in 40 ms steps).
     * The words of the segment still being spoken can change as more audio arrives.
     */
    words(): Promise<Word[]>;
    get text(): string;
    /** Seconds of audio received. */
    get duration(): number;
    get isFinished(): boolean;
    /** Signal end of audio, flush the decoder and resolve to the final transcript. */
    finish(): Promise<string>;
}
/**
 * Streaming speech recogniser for Khmer, and for other languages with a model for each.
 *
 *     const asr = await KiriASR.load({ model: "/models/kiri-asr/" });
 *     const result = await asr.transcribe(file);
 *     console.log(result.text);
 */
export declare class KiriASR {
    /** The engine underneath. */
    readonly recognizer: Recognizer;
    private readonly bpeModel;
    static readonly sampleRate = 16000;
    readonly sampleRate = 16000;
    readonly endpointing: boolean;
    readonly decodingMethod: DecodingMethod;
    readonly hotwordsScore: number;
    /** The parsed hotwords the recogniser was created with: [phrase, bonus]. */
    readonly hotwords: [string, number][];
    /** Those of them with characters the model cannot write. */
    readonly skippedHotwords: string[];
    /** The model's language: the one asked for, or the only one the model knows. Null if it knows several and none was named. */
    readonly language: Language | null;
    /** @internal Seconds of silence appended at the end, at least. */
    readonly tailPadding: number;
    private tokenizer;
    private readonly splitterOption;
    private readonly khmerWords;
    private constructor();
    /** What stands between two segments: nothing in Chinese, a space in the other languages. */
    get separator(): string;
    /** The Khmer word splitter used for word timestamps (loads the built-in one on first use), or null for none. */
    wordSplitter(): Promise<WordSplitter | null>;
    /** The words of segments (from a Result or a Stream) with their start and end times. */
    wordsOf(segments: readonly Segment[]): Promise<Word[]>;
    /** Downloads the model files and creates the recogniser. */
    static load(options?: KiriASROptions): Promise<KiriASR>;
    private defaultGraph;
    /** The graph (or null) and the skipped ones for a list of parsed hotwords. */
    private hotwordGraph;
    /**
     * A new live stream. `hotwords` gives this stream its own list instead of the
     * recogniser's; an empty list switches them off for this stream.
     */
    createStream(options?: StreamOptions): Stream;
    private samplesOf;
    /**
     * Transcribe an audio file (a File, Blob or ArrayBuffer of its bytes) or an array of
     * samples together with `sampleRate`.
     */
    transcribe(audio: AudioInput | Blob | ArrayBuffer, options?: TranscribeOptions): Promise<Result>;
    /**
     * Feed audio in small pieces, as a microphone would, yielding the transcript each
     * time it changes. The last value is the final transcript.
     */
    streamFile(audio: AudioInput | Blob | ArrayBuffer, options?: {
        sampleRate?: number;
        chunkSeconds?: number;
    }): AsyncGenerator<string, void, void>;
    /** Frees the model. The recogniser and its streams cannot be used afterwards. */
    release(): Promise<void>;
}
//# sourceMappingURL=recognizer.d.ts.map