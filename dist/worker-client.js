/**
 * KiriASR in a Web Worker: the same calls as KiriASR, but the model runs off the main
 * thread, so the page stays responsive while audio is decoded.
 */
import { decodeAudio, toMonoFloat32 } from "./audio.js";
const pageUrl = () => typeof document !== "undefined" ? document.baseURI : typeof location !== "undefined" ? location.href : undefined;
/** URLs are resolved on the page: a worker would resolve them against its own script. */
function absolute(source) {
    if (typeof source === "string")
        return new URL(source, pageUrl()).href;
    if (source instanceof URL)
        return source.href;
    return source;
}
/** Marks a load that failed before the model files had arrived. */
class DownloadFailed extends Error {
    cause;
    constructor(cause) {
        super("download failed");
        this.cause = cause;
    }
}
/** A live recognition stream that is decoded in the worker. */
export class WorkerStream {
    owner;
    id;
    skippedHotwords;
    state = { text: "", partial: "", segments: [], duration: 0, finished: false };
    /** Use KiriASRWorker.createStream(). */
    constructor(owner, id, 
    /** Hotwords with characters the model cannot write. */
    skippedHotwords) {
        this.owner = owner;
        this.id = id;
        this.skippedHotwords = skippedHotwords;
    }
    /** Add audio; resolves to the transcript so far. */
    async feed(samples, sampleRate = 16000) {
        const mono = toMonoFloat32(samples);
        this.state = (await this.owner.call({ op: "feed", stream: this.id, samples: mono, sampleRate }));
        return this.state.text;
    }
    /** Signal end of audio and resolve to the final transcript. */
    async finish() {
        if (!this.state.finished)
            this.state = (await this.owner.call({ op: "finish", stream: this.id }));
        return this.state.text;
    }
    /** Drops the stream in the worker: one that will not be finished, or a finished one whose words are no longer needed. */
    async close() {
        await this.owner.call({ op: "closeStream", stream: this.id });
    }
    /**
     * Every word so far with its start and end time in seconds. Also works after finish(),
     * for the last few streams that were finished (the worker keeps 8).
     */
    async words() {
        return (await this.owner.call({ op: "words", stream: this.id }));
    }
    /** The values below are those of the last feed() or finish() that resolved. */
    get text() {
        return this.state.text;
    }
    get partial() {
        return this.state.partial;
    }
    /** `tokens` of a segment are filled in once the stream is finished. */
    get segments() {
        return this.state.segments;
    }
    get duration() {
        return this.state.duration;
    }
    get isFinished() {
        return this.state.finished;
    }
}
export class KiriASRWorker {
    worker;
    ownWorker;
    sampleRate = 16000;
    pending = new Map();
    nextId = 1;
    info;
    constructor(worker, ownWorker) {
        this.worker = worker;
        this.ownWorker = ownWorker;
        worker.addEventListener("message", (e) => {
            const r = e.data;
            const p = this.pending.get(r.id);
            if (!p)
                return;
            if ("event" in r)
                return p.event?.(r);
            this.pending.delete(r.id);
            if (r.ok)
                p.resolve(r.result);
            else
                p.reject(new Error(r.error));
        });
        worker.addEventListener("error", (e) => {
            const error = new Error(`The recognition worker failed: ${e.message || "could not load or run the worker script"}`);
            for (const p of this.pending.values())
                p.reject(error);
            this.pending.clear();
        });
    }
    /** Starts the worker, downloads the model in it and creates the recogniser. */
    static async load(options = {}) {
        const own = !(typeof Worker !== "undefined" && options.worker instanceof Worker);
        const plain = (e) => {
            throw e instanceof DownloadFailed ? e.cause : e;
        };
        if (!own || !((options.numThreads ?? 1) > 1))
            return KiriASRWorker.start(options).catch(plain);
        try {
            return await KiriASRWorker.start(options);
        }
        catch (e) {
            // Threads inside a worker are workers started by a worker; where the browser does not
            // allow that, the model is loaded again in a fresh worker on one thread.
            if (e instanceof DownloadFailed)
                return plain(e);
            console.warn(`kiri-asr: could not start with ${options.numThreads} threads in a worker (${e.message}); using 1 thread`);
            return KiriASRWorker.start({ ...options, numThreads: 1 }).catch(plain);
        }
    }
    static async start(options) {
        const { worker: given, onProgress, ...rest } = options;
        const own = !(typeof Worker !== "undefined" && given instanceof Worker);
        let downloaded = false;
        const worker = own
            ? new Worker(given ? given : new URL("./worker.js", import.meta.url), { type: "module" })
            : given;
        const client = new KiriASRWorker(worker, own);
        const load = { ...rest };
        if (typeof load.model === "string" || load.model instanceof URL)
            load.model = absolute(String(load.model));
        else if (load.model) {
            const files = { ...load.model };
            for (const key of Object.keys(files))
                files[key] = absolute(files[key]);
            load.model = files;
        }
        if (typeof load.khmerWords === "string" || load.khmerWords instanceof URL)
            load.khmerWords = absolute(String(load.khmerWords));
        if (typeof load.wasmPaths === "string")
            load.wasmPaths = absolute(load.wasmPaths);
        else if (load.wasmPaths) {
            const { wasm, mjs } = load.wasmPaths;
            load.wasmPaths = { ...(wasm ? { wasm: absolute(String(wasm)) } : {}), ...(mjs ? { mjs: absolute(String(mjs)) } : {}) };
        }
        try {
            client.info = (await client.call({ op: "load", options: load, progress: true }, (r) => {
                if (!("event" in r) || r.event !== "progress")
                    return;
                if (r.progress.file === "encoder" && r.progress.total > 0 && r.progress.loaded >= r.progress.total)
                    downloaded = true;
                onProgress?.(r.progress);
            }));
        }
        catch (e) {
            client.terminate();
            // an error before the model arrived is about the download, not about starting the model
            throw downloaded ? e : new DownloadFailed(e);
        }
        return client;
    }
    /** @internal */
    call(message, event, transfer = []) {
        const id = this.nextId++;
        return new Promise((resolve, reject) => {
            this.pending.set(id, event ? { resolve, reject, event } : { resolve, reject });
            this.worker.postMessage({ ...message, id }, transfer);
        });
    }
    /** The model's language; see KiriASR.language. */
    get language() {
        return this.info.language;
    }
    /** What stands between two segments: nothing in Chinese, a space in the other languages. */
    get separator() {
        return this.info.separator;
    }
    get decodingMethod() {
        return this.info.decodingMethod;
    }
    get endpointing() {
        return this.info.endpointing;
    }
    get hotwordsScore() {
        return this.info.hotwordsScore;
    }
    get hotwords() {
        return this.info.hotwords;
    }
    get skippedHotwords() {
        return this.info.skippedHotwords;
    }
    /** A new live stream; see KiriASR.createStream(). */
    async createStream(options = {}) {
        const hotwords = options.hotwords === null || options.hotwords === undefined || typeof options.hotwords === "string"
            ? options.hotwords
            : [...options.hotwords];
        const r = (await this.call({ op: "createStream", options: { ...options, hotwords } }));
        return new WorkerStream(this, r.stream, r.skippedHotwords);
    }
    /**
     * Transcribe an audio file (File, Blob or ArrayBuffer; decoded on the page) or an array
     * of samples together with `sampleRate`.
     */
    async transcribe(audio, options = {}) {
        let samples;
        let sampleRate;
        let own = false;
        if (audio instanceof ArrayBuffer || (typeof Blob !== "undefined" && audio instanceof Blob)) {
            ({ samples, sampleRate } = await decodeAudio(audio));
            own = true; // nobody else holds these samples: move them, do not copy
        }
        else {
            if (options.sampleRate === undefined)
                throw new Error("sampleRate is required when passing samples instead of a file");
            samples = toMonoFloat32(audio);
            sampleRate = options.sampleRate;
        }
        const onPartial = options.onPartial;
        return (await this.call({ op: "transcribe", samples, sampleRate, chunkSeconds: options.chunkSeconds, partials: Boolean(onPartial), words: Boolean(options.words) }, (r) => {
            if ("event" in r && r.event === "partial")
                onPartial?.(r.text);
        }, own && samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength ? [samples.buffer] : []));
    }
    /** Frees the model and stops the worker (if this object started it). */
    terminate() {
        const error = new Error("The recognition worker was stopped");
        for (const p of this.pending.values())
            p.reject(error);
        this.pending.clear();
        if (this.ownWorker)
            this.worker.terminate();
        else
            this.worker.postMessage({ id: 0, op: "release" });
    }
}
//# sourceMappingURL=worker-client.js.map