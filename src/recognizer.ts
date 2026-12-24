/** Streaming ASR: the public API. The recognition engine is in engine.ts. */
import * as defaultOrt from "onnxruntime-web/wasm";
import { decodeAudio, toMonoFloat32, type AudioInput } from "./audio.js";
import { Recognizer, type DecodingMethod, type EngineStream, type OrtRuntime } from "./model/engine.js";
import { SAMPLE_RATE } from "./model/features.js";
import { buildGraph, parseHotwords, Tokenizer, type ContextGraph } from "./model/hotwords.js";
import { LANGUAGE_CODES, languageCode, type Language } from "./languages.js";
import { fetchModel, isModelFiles, resolveLanguage, resolveModelFiles, type DownloadProgress, type ModelFiles, type Precision } from "./loader.js";
import { normalizeText, strip } from "./text.js";
import { loadKhmerWords, type KhmerWordsSource, type WordSplitter } from "./khmer-words.js";
import { buildWords, type Token, type Word } from "./words.js";

/** How long onnxruntime-web may take to start when more than one thread is asked for. */
const THREAD_START_TIMEOUT_MS = 20000;
/** Silence appended at the end so the last chunk is decoded. Models with larger chunks get more. */
const TAIL_PADDING_S = 0.66;
/** Languages whose model writes the last full stop only after a longer silence. */
const LANGUAGE_TAIL_PADDING_S: Partial<Record<Language, number>> = { zh: 2.4 };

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
  wasmPaths?: string | { wasm?: string | URL; mjs?: string | URL };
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

function hotwordLines(hotwords: Hotwords | null | undefined): string[] {
  if (hotwords === null || hotwords === undefined) return [];
  return typeof hotwords === "string" ? hotwords.split(/\r\n|\r|\n/) : [...hotwords];
}

/** Lets the page handle events between two pieces of work. */
const breathe = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

/** A live recognition stream. Feed audio as it arrives, read `text` any time. */
export class Stream {
  /** Hotwords with characters the model cannot write. */
  readonly skippedHotwords: string[];
  private readonly rec: Recognizer;
  private readonly stream: EngineStream;
  private readonly closed: Segment[] = [];
  private fed = 0.0;                    // seconds of audio received
  private segStart = 0.0;
  private rate: number | null = null;   // sample rate of this stream's input
  private finished = false;
  private queue: Promise<unknown> = Promise.resolve();

  /** Use KiriASR.createStream(). */
  constructor(private readonly asr: KiriASR, contextGraph?: ContextGraph | null, skippedHotwords: readonly string[] = []) {
    this.rec = asr.recognizer;
    this.stream = this.rec.createStream(contextGraph);
    this.skippedHotwords = [...skippedHotwords];
  }

  /** Calls on one stream run one after the other, in the order they were made. */
  private inOrder<T>(work: () => Promise<T>): Promise<T> {
    const result = this.queue.then(work);
    this.queue = result.catch(() => undefined);
    return result;
  }

  /**
   * Add audio (float in [-1, 1] or integer PCM; one channel or a list of channels).
   * Any sample rate works, but it must stay the same for the whole stream.
   * Resolves to the transcript so far.
   */
  feed(samples: AudioInput, sampleRate: number = SAMPLE_RATE): Promise<string> {
    return this.inOrder(async () => {
      if (this.finished) throw new Error("Stream is finished; create a new one");
      const rate = Math.trunc(sampleRate);
      if (!(rate > 0)) throw new Error(`Invalid sample rate ${sampleRate}`);
      if (this.rate === null) this.rate = rate;
      else if (rate !== this.rate) {
        throw new Error(`Sample rate changed within a stream (${this.rate} -> ${rate}); resample first or start a new stream`);
      }
      const a = toMonoFloat32(samples);
      if (a.length) {
        this.stream.acceptWaveform(rate, a);
        this.fed += a.length / rate;
        await this.decode();
      }
      return this.text;
    });
  }

  private async decode(): Promise<void> {
    while (this.rec.isReady(this.stream)) await this.rec.decodeStream(this.stream);
    if (this.asr.endpointing && this.rec.isEndpoint(this.stream)) this.closeSegment();
  }

  private closeSegment(): void {
    const text = strip(this.rec.getResult(this.stream));
    if (text) this.closed.push({ start: this.segStart, end: this.fed, text, tokens: this.rec.getTokens(this.stream) });
    this.rec.reset(this.stream);
    this.segStart = this.fed;
  }

  /** Text of the segment currently being spoken. */
  get partial(): string {
    return this.finished ? "" : strip(this.rec.getResult(this.stream));
  }

  /** Segments closed so far (only grows when endpointing is on, or after finish()). */
  get segments(): Segment[] {
    return this.closed.map((s) => ({ ...s }));
  }
  /**
   * Every word so far with its start and end time in seconds (estimates, in 40 ms steps).
   * The words of the segment still being spoken can change as more audio arrives.
   */
  async words(): Promise<Word[]> {
    const split = await this.asr.wordSplitter();
    const words = this.closed.flatMap((s) => buildWords(s.tokens, s.start, s.end, split));
    if (!this.finished) words.push(...buildWords(this.rec.getTokens(this.stream), this.segStart, this.fed, split));
    return words;
  }

  get text(): string {
    const parts = this.closed.map((s) => s.text);
    const partial = this.partial;
    if (partial) parts.push(partial);
    return parts.join(this.asr.separator);
  }

  /** Seconds of audio received. */
  get duration(): number {
    return this.fed;
  }

  get isFinished(): boolean {
    return this.finished;
  }

  /** Signal end of audio, flush the decoder and resolve to the final transcript. */
  finish(): Promise<string> {
    return this.inOrder(async () => {
      if (!this.finished) {
        const sr = this.rate ?? SAMPLE_RATE;
        const tail = Math.max(this.asr.tailPadding, this.rec.chunkFrames * 0.01 + 0.21);
        this.stream.acceptWaveform(sr, new Float32Array(Math.trunc(tail * sr)));
        this.stream.inputFinished();
        while (this.rec.isReady(this.stream)) await this.rec.decodeStream(this.stream);
        const text = strip(this.rec.getResult(this.stream));
        if (text) this.closed.push({ start: this.segStart, end: this.fed, text, tokens: this.rec.getTokens(this.stream) });
        this.finished = true;
      }
      return this.text;
    });
  }
}

/**
 * Streaming speech recogniser for Khmer, and for other languages with a model for each.
 *
 *     const asr = await KiriASR.load({ model: "/models/kiri-asr/" });
 *     const result = await asr.transcribe(file);
 *     console.log(result.text);
 */
export class KiriASR {
  static readonly sampleRate = SAMPLE_RATE;
  readonly sampleRate = SAMPLE_RATE;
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
  private tokenizer: Tokenizer | null = null;
  private readonly splitterOption: WordSplitter | false | null;
  private readonly khmerWords: KhmerWordsSource | undefined;

  private constructor(
    /** The engine underneath. */
    readonly recognizer: Recognizer,
    o: KiriASROptions,
    private readonly bpeModel: Uint8Array | null,
    hotwords: [string, number][],
    skipped: string[],
    language: Language | null,
  ) {
    this.language = language;
    this.tailPadding = (language && LANGUAGE_TAIL_PADDING_S[language]) || TAIL_PADDING_S;
    this.endpointing = Boolean(o.endpointing);
    this.decodingMethod = recognizer.decodingMethod;
    this.hotwordsScore = o.hotwordsScore ?? 3.0;
    this.hotwords = hotwords;
    this.skippedHotwords = skipped;
    this.splitterOption = o.wordSplitter ?? null;
    this.khmerWords = o.khmerWords;
  }
  /** What stands between two segments: nothing in Chinese, a space in the other languages. */
  get separator(): string {
    return this.language === "zh" ? "" : " ";
  }
  /** The Khmer word splitter used for word timestamps (loads the built-in one on first use), or null for none. */
  async wordSplitter(): Promise<WordSplitter | null> {
    if (this.splitterOption === false) return null;
    return this.splitterOption ?? loadKhmerWords(this.khmerWords);
  }
  /** The words of segments (from a Result or a Stream) with their start and end times. */
  async wordsOf(segments: readonly Segment[]): Promise<Word[]> {
    const split = await this.wordSplitter();
    return segments.flatMap((s) => buildWords(s.tokens, s.start, s.end, split));
  }

  /** Downloads the model files and creates the recogniser. */
  static async load(options: KiriASROptions = {}): Promise<KiriASR> {
    const o = options;
    const precision = o.precision ?? "fp32";
    const decodingMethod = o.decodingMethod ?? "greedy_search";
    if (decodingMethod !== "greedy_search" && decodingMethod !== "modified_beam_search") {
      throw new Error(`decodingMethod must be 'greedy_search' or 'modified_beam_search', got ${JSON.stringify(decodingMethod)}`);
    }
    const hotwordsScore = o.hotwordsScore ?? 3.0;
    const parsed = parseHotwords(hotwordLines(o.hotwords), hotwordsScore);
    if (parsed.length && decodingMethod !== "modified_beam_search") {
      throw new Error("hotwords need decodingMethod='modified_beam_search'");
    }
    const fetching = { fetchOptions: o.fetchOptions, cache: o.cache };
    let model = o.model;
    let language = o.language ? languageCode(o.language) : null;
    // files given one by one are what they are: the language then only says how to join segments
    if (!isModelFiles(model)) ({ model, language } = await resolveLanguage(model, language, fetching));
    const { files, bpeOptional } = resolveModelFiles(model, precision);
    // bpe.model is only read for hotwords, and those only work with beam search
    const bytes = await fetchModel(files, {
      ...fetching, onProgress: o.onProgress,
      needBpe: decodingMethod === "modified_beam_search", bpeOptional,
    });

    const ort = o.ort ?? (defaultOrt as unknown as OrtRuntime);
    const numThreads = Math.max(1, Math.trunc(o.numThreads ?? 1));
    const wasm = (ort as { env?: { wasm?: { numThreads?: number; wasmPaths?: unknown; initTimeout?: number } } }).env?.wasm;
    if (wasm) {
      // one thread needs no SharedArrayBuffer, so no special HTTP headers
      wasm.numThreads = numThreads;
      if (o.wasmPaths !== undefined) wasm.wasmPaths = o.wasmPaths;
      // threads that cannot start would leave the load waiting for ever: give up instead
      if (numThreads > 1 && !wasm.initTimeout) wasm.initTimeout = THREAD_START_TIMEOUT_MS;
    }
    const endpointSilence = o.endpointSilence ?? 1.2;
    const recognizer = await Recognizer.create({
      ort, encoder: bytes.encoder, decoder: bytes.decoder, joiner: bytes.joiner, tokens: bytes.tokens,
      numThreads, decodingMethod, blankPenalty: o.blankPenalty ?? 0.0,
      enableEndpointDetection: Boolean(o.endpointing),
      rule1MinTrailingSilence: Math.max(2.4, endpointSilence),
      rule2MinTrailingSilence: endpointSilence,
      rule3MinUtteranceLength: 20.0,
    });
    // a model that knows one language only says which
    const known = bytes.config.languages;
    if (language === null && known?.length === 1) language = LANGUAGE_CODES.find((c) => c === known[0]) ?? null;
    const asr = new KiriASR(recognizer, o, bytes.bpeModel, parsed, [], language);
    if (parsed.length) {
      const { graph, skipped } = asr.hotwordGraph(parsed);
      asr.skippedHotwords.push(...skipped);
      asr.defaultGraph = graph;
    }
    return asr;
  }

  private defaultGraph: ContextGraph | null = null;

  /** The graph (or null) and the skipped ones for a list of parsed hotwords. */
  private hotwordGraph(parsed: [string, number][]): { graph: ContextGraph | null; skipped: string[] } {
    if (parsed.length === 0) return { graph: null, skipped: [] };
    if (this.decodingMethod !== "modified_beam_search") {
      throw new Error("hotwords need decodingMethod='modified_beam_search'");
    }
    if (this.tokenizer === null) this.tokenizer = Tokenizer.fromFiles(this.recognizer.tokens, this.bpeModel);
    const { graph, skipped } = buildGraph(parsed, this.tokenizer, normalizeText);
    return { graph: graph.numPhrases ? graph : null, skipped };
  }

  /**
   * A new live stream. `hotwords` gives this stream its own list instead of the
   * recogniser's; an empty list switches them off for this stream.
   */
  createStream(options: StreamOptions = {}): Stream {
    if (options.hotwords === null || options.hotwords === undefined) {
      return new Stream(this, this.defaultGraph, this.skippedHotwords);
    }
    const parsed = parseHotwords(hotwordLines(options.hotwords), options.hotwordsScore ?? this.hotwordsScore);
    const { graph, skipped } = this.hotwordGraph(parsed);
    return new Stream(this, graph, skipped);
  }

  private async samplesOf(audio: AudioInput | Blob | ArrayBuffer, sampleRate?: number): Promise<{ samples: Float32Array; sr: number }> {
    if (audio instanceof ArrayBuffer || (typeof Blob !== "undefined" && audio instanceof Blob)) {
      const decoded = await decodeAudio(audio);
      return { samples: decoded.samples, sr: decoded.sampleRate };
    }
    if (sampleRate === undefined) throw new Error("sampleRate is required when passing samples instead of a file");
    return { samples: toMonoFloat32(audio as AudioInput), sr: Math.trunc(sampleRate) };
  }

  /**
   * Transcribe an audio file (a File, Blob or ArrayBuffer of its bytes) or an array of
   * samples together with `sampleRate`.
   */
  async transcribe(audio: AudioInput | Blob | ArrayBuffer, options: TranscribeOptions = {}): Promise<Result> {
    const { samples, sr } = await this.samplesOf(audio, options.sampleRate);
    const t0 = performance.now();
    const stream = this.createStream();
    const step = Math.max(1, Math.trunc(sr * (options.chunkSeconds ?? 1.0)));
    let last: string | null = null;
    for (let i = 0; i < samples.length; i += step) {
      const text = await stream.feed(samples.subarray(i, i + step), sr);
      if (options.onPartial && text !== last) options.onPartial((last = text));
      await breathe();
    }
    const text = await stream.finish();
    if (options.onPartial && text !== last) options.onPartial(text);
    const duration = samples.length / sr;
    const elapsed = (performance.now() - t0) / 1000;
    const result: Result = { text, duration, elapsed, segments: stream.segments, rtf: duration > 0 ? elapsed / duration : NaN };
    if (options.words) result.words = await stream.words();
    return result;
  }

  /**
   * Feed audio in small pieces, as a microphone would, yielding the transcript each
   * time it changes. The last value is the final transcript.
   */
  async *streamFile(audio: AudioInput | Blob | ArrayBuffer, options: { sampleRate?: number; chunkSeconds?: number } = {}): AsyncGenerator<string, void, void> {
    const { samples, sr } = await this.samplesOf(audio, options.sampleRate);
    const stream = this.createStream();
    const step = Math.max(1, Math.trunc(sr * (options.chunkSeconds ?? 0.1)));
    let last: string | null = null;
    for (let i = 0; i < samples.length; i += step) {
      const text = await stream.feed(samples.subarray(i, i + step), sr);
      if (text !== last) yield (last = text);
      await breathe();
    }
    const text = await stream.finish();
    if (text !== last) yield text;
  }

  /** Frees the model. The recogniser and its streams cannot be used afterwards. */
  release(): Promise<void> {
    return this.recognizer.release();
  }
}
