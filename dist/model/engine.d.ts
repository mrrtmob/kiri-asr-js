/**
 * Streaming transducer recognition on onnxruntime.
 *
 * The model is three ONNX files:
 *   encoder  feature frames + its own memory of the past -> one vector per 40 ms of audio
 *   decoder  the last two output tokens                  -> a vector summarising them
 *   joiner   encoder vector + decoder vector             -> a score for every token and for "nothing"
 *
 * A stream is decoded one encoder chunk at a time (the chunk length is fixed in the model
 * file), so text is available while audio is still arriving.
 *
 * Nothing here touches the DOM: it runs in a page, in a Web Worker and in Node.
 */
import type * as OrtTypes from "onnxruntime-web";
import type { ContextGraph, ContextNode } from "./hotwords.js";
/** Token id of "nothing on this frame". */
export declare const BLANK = 0;
/** Seconds of audio in one encoder output frame. */
export declare const FRAME_SECONDS = 0.04;
export type DecodingMethod = "greedy_search" | "modified_beam_search";
/** The parts of an onnxruntime JavaScript package the engine uses (onnxruntime-web, onnxruntime-node). */
export type OrtRuntime = Pick<typeof OrtTypes, "InferenceSession" | "Tensor">;
/** The token list of a tokens.txt file ("piece id" per line), in id order. */
export declare function loadTokens(text: string): string[];
/** One hypothesis of a stream. */
export interface Hypothesis {
    /** Context padding followed by the tokens written so far. */
    tokens: number[];
    logProb: number;
    /** Blank frames since the last token. */
    trailing: number;
    /** Position in the hotword graph, or null without hotwords. */
    state: ContextNode | null;
    /** The encoder frame each token was written on, counted from the stream start. */
    frames: number[];
}
/** State of one audio stream: buffered features, encoder memory, hypotheses. */
export declare class EngineStream {
    private readonly rec;
    /** Hotwords of this stream; by default the ones the recogniser was created with. */
    readonly contextGraph: ContextGraph | null;
    private resampler;
    private readonly fbank;
    /** Feature frames not yet given to the encoder. */
    frames: Float32Array[];
    encStates: Record<string, OrtTypes.Tensor>;
    inputDone: boolean;
    hyps: Map<string, Hypothesis>;
    framesDecoded: number;
    /** Encoder frames decoded since the stream began (never reset). */
    framesTotal: number;
    constructor(rec: Recognizer, contextGraph?: ContextGraph | null);
    /** Start a new segment. The encoder keeps its memory of the audio so far. */
    resetDecoding(): void;
    acceptWaveform(sampleRate: number, samples: Float32Array): void;
    inputFinished(): void;
    private push;
    /** The most likely hypothesis. A bonus held for a hotword that was never finished does not count. */
    best(): Hypothesis;
}
export interface RecognizerOptions {
    /** The onnxruntime package to run on, e.g. `import * as ort from "onnxruntime-web/wasm"`. */
    ort: OrtRuntime;
    /** Bytes of the three model files. */
    encoder: Uint8Array;
    decoder: Uint8Array;
    joiner: Uint8Array;
    /** Contents of tokens.txt, or the token list in id order. */
    tokens: string | readonly string[];
    numThreads?: number;
    decodingMethod?: DecodingMethod;
    blankPenalty?: number;
    maxActivePaths?: number;
    enableEndpointDetection?: boolean;
    rule1MinTrailingSilence?: number;
    rule2MinTrailingSilence?: number;
    rule3MinUtteranceLength?: number;
    contextGraph?: ContextGraph | null;
    /** Extra onnxruntime session options (merged over the defaults). */
    sessionOptions?: OrtTypes.InferenceSession.SessionOptions;
}
export declare class Recognizer {
    private readonly ort;
    private readonly encoder;
    private readonly decoder;
    private readonly joiner;
    /** Feature frames the encoder reads per call. */
    readonly chunkFrames: number;
    /** ... of which this many are new. */
    readonly chunkShift: number;
    readonly contextSize: number;
    readonly tokens: string[];
    readonly decodingMethod: DecodingMethod;
    readonly blankPenalty: number;
    readonly maxActivePaths: number;
    readonly endpointing: boolean;
    readonly rule1: number;
    readonly rule2: number;
    readonly rule3: number;
    readonly contextGraph: ContextGraph | null;
    /** The encoder's custom metadata, as stored in the model file. */
    readonly metadata: Record<string, string>;
    private readonly decCache;
    private readonly stateInputs;
    private readonly encOutputs;
    private readonly decOutput;
    private readonly joinerOutput;
    private constructor();
    static create(o: RecognizerOptions): Promise<Recognizer>;
    /** Frees the three onnxruntime sessions. The recogniser cannot be used afterwards. */
    release(): Promise<void>;
    /** The encoder's memory starts as zeros (shapes come from the model file). */
    initialStates(): Record<string, OrtTypes.Tensor>;
    private decoderOut;
    /** encFrame [D], dec: N vectors -> logits [N * vocab] (a fresh array). */
    private joinerLogits;
    /** contextGraph: left out = the recogniser's hotwords; null = none for this stream. */
    createStream(contextGraph?: ContextGraph | null): EngineStream;
    isReady(s: EngineStream): boolean;
    /** Run the encoder on one chunk and decode the frames it returns. */
    decodeStream(s: EngineStream): Promise<void>;
    private greedyStep;
    /** Keep the best few hypotheses; each may add at most one token per frame. */
    private beamStep;
    getResult(s: EngineStream): string;
    /**
     * The tokens of the current segment with the time each was written, in seconds from the
     * start of the stream. Joined, the tokens give getResult() ("▁" is a space).
     */
    getTokens(s: EngineStream): [string, number][];
    /** A pause long enough to end the segment, or a segment that has run too long. */
    isEndpoint(s: EngineStream): boolean;
    reset(s: EngineStream): void;
}
//# sourceMappingURL=engine.d.ts.map