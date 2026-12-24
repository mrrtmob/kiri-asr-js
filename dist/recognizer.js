/** Streaming ASR: the public API. The recognition engine is in engine.ts. */
import * as defaultOrt from "onnxruntime-web/wasm";
import { decodeAudio, toMonoFloat32 } from "./audio.js";
import { Recognizer } from "./model/engine.js";
import { SAMPLE_RATE } from "./model/features.js";
import { buildGraph, parseHotwords, Tokenizer } from "./model/hotwords.js";
import { LANGUAGE_CODES, languageCode } from "./languages.js";
import { fetchModel, isModelFiles, resolveLanguage, resolveModelFiles } from "./loader.js";
import { normalizeText, strip } from "./text.js";
import { loadKhmerWords } from "./khmer-words.js";
import { buildWords } from "./words.js";
/** How long onnxruntime-web may take to start when more than one thread is asked for. */
const THREAD_START_TIMEOUT_MS = 20000;
/** Silence appended at the end so the last chunk is decoded. Models with larger chunks get more. */
const TAIL_PADDING_S = 0.66;
/** Languages whose model writes the last full stop only after a longer silence. */
const LANGUAGE_TAIL_PADDING_S = { zh: 2.4 };
function hotwordLines(hotwords) {
    if (hotwords === null || hotwords === undefined)
        return [];
    return typeof hotwords === "string" ? hotwords.split(/\r\n|\r|\n/) : [...hotwords];
}
/** Lets the page handle events between two pieces of work. */
const breathe = () => new Promise((resolve) => setTimeout(resolve, 0));
/** A live recognition stream. Feed audio as it arrives, read `text` any time. */
export class Stream {
    asr;
    /** Hotwords with characters the model cannot write. */
    skippedHotwords;
    rec;
    stream;
    closed = [];
    fed = 0.0; // seconds of audio received
    segStart = 0.0;
    rate = null; // sample rate of this stream's input
    finished = false;
    queue = Promise.resolve();
    /** Use KiriASR.createStream(). */
    constructor(asr, contextGraph, skippedHotwords = []) {
        this.asr = asr;
        this.rec = asr.recognizer;
        this.stream = this.rec.createStream(contextGraph);
        this.skippedHotwords = [...skippedHotwords];
    }
    /** Calls on one stream run one after the other, in the order they were made. */
    inOrder(work) {
        const result = this.queue.then(work);
        this.queue = result.catch(() => undefined);
        return result;
    }
    /**
     * Add audio (float in [-1, 1] or integer PCM; one channel or a list of channels).
     * Any sample rate works, but it must stay the same for the whole stream.
     * Resolves to the transcript so far.
     */
    feed(samples, sampleRate = SAMPLE_RATE) {
        return this.inOrder(async () => {
            if (this.finished)
                throw new Error("Stream is finished; create a new one");
            const rate = Math.trunc(sampleRate);
            if (!(rate > 0))
                throw new Error(`Invalid sample rate ${sampleRate}`);
            if (this.rate === null)
                this.rate = rate;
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
    async decode() {
        while (this.rec.isReady(this.stream))
            await this.rec.decodeStream(this.stream);
        if (this.asr.endpointing && this.rec.isEndpoint(this.stream))
            this.closeSegment();
    }
    closeSegment() {
        const text = strip(this.rec.getResult(this.stream));
        if (text)
            this.closed.push({ start: this.segStart, end: this.fed, text, tokens: this.rec.getTokens(this.stream) });
        this.rec.reset(this.stream);
        this.segStart = this.fed;
    }
    /** Text of the segment currently being spoken. */
    get partial() {
        return this.finished ? "" : strip(this.rec.getResult(this.stream));
    }
    /** Segments closed so far (only grows when endpointing is on, or after finish()). */
    get segments() {
        return this.closed.map((s) => ({ ...s }));
    }
    /**
     * Every word so far with its start and end time in seconds (estimates, in 40 ms steps).
     * The words of the segment still being spoken can change as more audio arrives.
     */
    async words() {
        const split = await this.asr.wordSplitter();
        const words = this.closed.flatMap((s) => buildWords(s.tokens, s.start, s.end, split));
        if (!this.finished)
            words.push(...buildWords(this.rec.getTokens(this.stream), this.segStart, this.fed, split));
        return words;
    }
    get text() {
        const parts = this.closed.map((s) => s.text);
        const partial = this.partial;
        if (partial)
            parts.push(partial);
        return parts.join(this.asr.separator);
    }
    /** Seconds of audio received. */
    get duration() {
        return this.fed;
    }
    get isFinished() {
        return this.finished;
    }
    /** Signal end of audio, flush the decoder and resolve to the final transcript. */
    finish() {
        return this.inOrder(async () => {
            if (!this.finished) {
                const sr = this.rate ?? SAMPLE_RATE;
                const tail = Math.max(this.asr.tailPadding, this.rec.chunkFrames * 0.01 + 0.21);
                this.stream.acceptWaveform(sr, new Float32Array(Math.trunc(tail * sr)));
                this.stream.inputFinished();
                while (this.rec.isReady(this.stream))
                    await this.rec.decodeStream(this.stream);
                const text = strip(this.rec.getResult(this.stream));
                if (text)
                    this.closed.push({ start: this.segStart, end: this.fed, text, tokens: this.rec.getTokens(this.stream) });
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
    recognizer;
    bpeModel;
    static sampleRate = SAMPLE_RATE;
    sampleRate = SAMPLE_RATE;
    endpointing;
    decodingMethod;
    hotwordsScore;
    /** The parsed hotwords the recogniser was created with: [phrase, bonus]. */
    hotwords;
    /** Those of them with characters the model cannot write. */
    skippedHotwords;
    /** The model's language: the one asked for, or the only one the model knows. Null if it knows several and none was named. */
    language;
    /** @internal Seconds of silence appended at the end, at least. */
    tailPadding;
    tokenizer = null;
    splitterOption;
    khmerWords;
    constructor(
    /** The engine underneath. */
    recognizer, o, bpeModel, hotwords, skipped, language) {
        this.recognizer = recognizer;
        this.bpeModel = bpeModel;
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
    get separator() {
        return this.language === "zh" ? "" : " ";
    }
    /** The Khmer word splitter used for word timestamps (loads the built-in one on first use), or null for none. */
    async wordSplitter() {
        if (this.splitterOption === false)
            return null;
        return this.splitterOption ?? loadKhmerWords(this.khmerWords);
    }
    /** The words of segments (from a Result or a Stream) with their start and end times. */
    async wordsOf(segments) {
        const split = await this.wordSplitter();
        return segments.flatMap((s) => buildWords(s.tokens, s.start, s.end, split));
    }
    /** Downloads the model files and creates the recogniser. */
    static async load(options = {}) {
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
        if (!isModelFiles(model))
            ({ model, language } = await resolveLanguage(model, language, fetching));
        const { files, bpeOptional } = resolveModelFiles(model, precision);
        // bpe.model is only read for hotwords, and those only work with beam search
        const bytes = await fetchModel(files, {
            ...fetching, onProgress: o.onProgress,
            needBpe: decodingMethod === "modified_beam_search", bpeOptional,
        });
        const ort = o.ort ?? defaultOrt;
        const numThreads = Math.max(1, Math.trunc(o.numThreads ?? 1));
        const wasm = ort.env?.wasm;
        if (wasm) {
            // one thread needs no SharedArrayBuffer, so no special HTTP headers
            wasm.numThreads = numThreads;
            if (o.wasmPaths !== undefined)
                wasm.wasmPaths = o.wasmPaths;
            // threads that cannot start would leave the load waiting for ever: give up instead
            if (numThreads > 1 && !wasm.initTimeout)
                wasm.initTimeout = THREAD_START_TIMEOUT_MS;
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
        if (language === null && known?.length === 1)
            language = LANGUAGE_CODES.find((c) => c === known[0]) ?? null;
        const asr = new KiriASR(recognizer, o, bytes.bpeModel, parsed, [], language);
        if (parsed.length) {
            const { graph, skipped } = asr.hotwordGraph(parsed);
            asr.skippedHotwords.push(...skipped);
            asr.defaultGraph = graph;
        }
        return asr;
    }
    defaultGraph = null;
    /** The graph (or null) and the skipped ones for a list of parsed hotwords. */
    hotwordGraph(parsed) {
        if (parsed.length === 0)
            return { graph: null, skipped: [] };
        if (this.decodingMethod !== "modified_beam_search") {
            throw new Error("hotwords need decodingMethod='modified_beam_search'");
        }
        if (this.tokenizer === null)
            this.tokenizer = Tokenizer.fromFiles(this.recognizer.tokens, this.bpeModel);
        const { graph, skipped } = buildGraph(parsed, this.tokenizer, normalizeText);
        return { graph: graph.numPhrases ? graph : null, skipped };
    }
    /**
     * A new live stream. `hotwords` gives this stream its own list instead of the
     * recogniser's; an empty list switches them off for this stream.
     */
    createStream(options = {}) {
        if (options.hotwords === null || options.hotwords === undefined) {
            return new Stream(this, this.defaultGraph, this.skippedHotwords);
        }
        const parsed = parseHotwords(hotwordLines(options.hotwords), options.hotwordsScore ?? this.hotwordsScore);
        const { graph, skipped } = this.hotwordGraph(parsed);
        return new Stream(this, graph, skipped);
    }
    async samplesOf(audio, sampleRate) {
        if (audio instanceof ArrayBuffer || (typeof Blob !== "undefined" && audio instanceof Blob)) {
            const decoded = await decodeAudio(audio);
            return { samples: decoded.samples, sr: decoded.sampleRate };
        }
        if (sampleRate === undefined)
            throw new Error("sampleRate is required when passing samples instead of a file");
        return { samples: toMonoFloat32(audio), sr: Math.trunc(sampleRate) };
    }
    /**
     * Transcribe an audio file (a File, Blob or ArrayBuffer of its bytes) or an array of
     * samples together with `sampleRate`.
     */
    async transcribe(audio, options = {}) {
        const { samples, sr } = await this.samplesOf(audio, options.sampleRate);
        const t0 = performance.now();
        const stream = this.createStream();
        const step = Math.max(1, Math.trunc(sr * (options.chunkSeconds ?? 1.0)));
        let last = null;
        for (let i = 0; i < samples.length; i += step) {
            const text = await stream.feed(samples.subarray(i, i + step), sr);
            if (options.onPartial && text !== last)
                options.onPartial((last = text));
            await breathe();
        }
        const text = await stream.finish();
        if (options.onPartial && text !== last)
            options.onPartial(text);
        const duration = samples.length / sr;
        const elapsed = (performance.now() - t0) / 1000;
        const result = { text, duration, elapsed, segments: stream.segments, rtf: duration > 0 ? elapsed / duration : NaN };
        if (options.words)
            result.words = await stream.words();
        return result;
    }
    /**
     * Feed audio in small pieces, as a microphone would, yielding the transcript each
     * time it changes. The last value is the final transcript.
     */
    async *streamFile(audio, options = {}) {
        const { samples, sr } = await this.samplesOf(audio, options.sampleRate);
        const stream = this.createStream();
        const step = Math.max(1, Math.trunc(sr * (options.chunkSeconds ?? 0.1)));
        let last = null;
        for (let i = 0; i < samples.length; i += step) {
            const text = await stream.feed(samples.subarray(i, i + step), sr);
            if (text !== last)
                yield (last = text);
            await breathe();
        }
        const text = await stream.finish();
        if (text !== last)
            yield text;
    }
    /** Frees the model. The recogniser and its streams cannot be used afterwards. */
    release() {
        return this.recognizer.release();
    }
}
//# sourceMappingURL=recognizer.js.map