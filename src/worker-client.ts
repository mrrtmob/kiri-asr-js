/**
 * KiriASR in a Web Worker: the same calls as KiriASR, but the model runs off the main
 * thread, so the page stays responsive while audio is decoded.
 */
import { decodeAudio, toMonoFloat32, type AudioInput } from "./audio.js";
import type { DownloadProgress, ModelFiles, ModelSource } from "./loader.js";
import type { Language } from "./languages.js";
import type { Result, Segment, StreamOptions, TranscribeOptions } from "./recognizer.js";
import type { Word } from "./words.js";
import type { LoadedInfo, Reply, Request, StreamState, WorkerLoadOptions } from "./worker-protocol.js";

export interface KiriASRWorkerOptions extends WorkerLoadOptions {
  /**
   * The worker to use, or the URL of the worker script (dist/worker.js, or
   * dist/browser/worker.js for the bundled build). Left out: "./worker.js" next to this file.
   */
  worker?: Worker | URL | string;
  /** Called while the model files download. */
  onProgress?: (p: DownloadProgress) => void;
}

type Send = Request extends infer R ? (R extends { id: number } ? Omit<R, "id"> : never) : never;

const pageUrl = (): string | undefined =>
  typeof document !== "undefined" ? document.baseURI : typeof location !== "undefined" ? location.href : undefined;

/** URLs are resolved on the page: a worker would resolve them against its own script. */
function absolute<T>(source: T): T {
  if (typeof source === "string") return new URL(source, pageUrl()).href as T;
  if (source instanceof URL) return source.href as T;
  return source;
}

/** Marks a load that failed before the model files had arrived. */
class DownloadFailed extends Error {
  constructor(override readonly cause: unknown) {
    super("download failed");
  }
}

/** A live recognition stream that is decoded in the worker. */
export class WorkerStream {
  private state: StreamState = { text: "", partial: "", segments: [], duration: 0, finished: false };

  /** Use KiriASRWorker.createStream(). */
  constructor(
    private readonly owner: KiriASRWorker,
    private readonly id: number,
    /** Hotwords with characters the model cannot write. */
    readonly skippedHotwords: string[],
  ) {}

  /** Add audio; resolves to the transcript so far. */
  async feed(samples: AudioInput, sampleRate = 16000): Promise<string> {
    const mono = toMonoFloat32(samples);
    this.state = (await this.owner.call({ op: "feed", stream: this.id, samples: mono, sampleRate })) as StreamState;
    return this.state.text;
  }

  /** Signal end of audio and resolve to the final transcript. */
  async finish(): Promise<string> {
    if (!this.state.finished) this.state = (await this.owner.call({ op: "finish", stream: this.id })) as StreamState;
    return this.state.text;
  }

  /** Drops the stream in the worker: one that will not be finished, or a finished one whose words are no longer needed. */
  async close(): Promise<void> {
    await this.owner.call({ op: "closeStream", stream: this.id });
  }

  /**
   * Every word so far with its start and end time in seconds. Also works after finish(),
   * for the last few streams that were finished (the worker keeps 8).
   */
  async words(): Promise<Word[]> {
    return (await this.owner.call({ op: "words", stream: this.id })) as Word[];
  }

  /** The values below are those of the last feed() or finish() that resolved. */
  get text(): string {
    return this.state.text;
  }
  get partial(): string {
    return this.state.partial;
  }
  /** `tokens` of a segment are filled in once the stream is finished. */
  get segments(): Segment[] {
    return this.state.segments;
  }
  get duration(): number {
    return this.state.duration;
  }
  get isFinished(): boolean {
    return this.state.finished;
  }
}

export class KiriASRWorker {
  readonly sampleRate = 16000;
  private readonly pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void; event?: (r: Reply) => void }>();
  private nextId = 1;
  private info!: LoadedInfo;

  private constructor(private readonly worker: Worker, private readonly ownWorker: boolean) {
    worker.addEventListener("message", (e: MessageEvent<Reply>) => {
      const r = e.data;
      const p = this.pending.get(r.id);
      if (!p) return;
      if ("event" in r) return p.event?.(r);
      this.pending.delete(r.id);
      if (r.ok) p.resolve(r.result);
      else p.reject(new Error(r.error));
    });
    worker.addEventListener("error", (e: ErrorEvent) => {
      const error = new Error(`The recognition worker failed: ${e.message || "could not load or run the worker script"}`);
      for (const p of this.pending.values()) p.reject(error);
      this.pending.clear();
    });
  }

  /** Starts the worker, downloads the model in it and creates the recogniser. */
  static async load(options: KiriASRWorkerOptions = {}): Promise<KiriASRWorker> {
    const own = !(typeof Worker !== "undefined" && options.worker instanceof Worker);
    const plain = (e: unknown): never => {
      throw e instanceof DownloadFailed ? e.cause : e;
    };
    if (!own || !((options.numThreads ?? 1) > 1)) return KiriASRWorker.start(options).catch(plain);
    try {
      return await KiriASRWorker.start(options);
    } catch (e) {
      // Threads inside a worker are workers started by a worker; where the browser does not
      // allow that, the model is loaded again in a fresh worker on one thread.
      if (e instanceof DownloadFailed) return plain(e);
      console.warn(`kiri-asr: could not start with ${options.numThreads} threads in a worker (${(e as Error).message}); using 1 thread`);
      return KiriASRWorker.start({ ...options, numThreads: 1 }).catch(plain);
    }
  }

  private static async start(options: KiriASRWorkerOptions): Promise<KiriASRWorker> {
    const { worker: given, onProgress, ...rest } = options;
    const own = !(typeof Worker !== "undefined" && given instanceof Worker);
    let downloaded = false;
    const worker = own
      ? new Worker(given ? (given as URL | string) : new URL("./worker.js", import.meta.url), { type: "module" })
      : (given as Worker);
    const client = new KiriASRWorker(worker, own);
    const load: WorkerLoadOptions = { ...rest };
    if (typeof load.model === "string" || load.model instanceof URL) load.model = absolute(String(load.model));
    else if (load.model) {
      const files = { ...load.model } as Record<string, ModelSource | null | undefined>;
      for (const key of Object.keys(files)) files[key] = absolute(files[key]);
      load.model = files as unknown as ModelFiles;
    }
    if (typeof load.khmerWords === "string" || load.khmerWords instanceof URL) load.khmerWords = absolute(String(load.khmerWords));
    if (typeof load.wasmPaths === "string") load.wasmPaths = absolute(load.wasmPaths);
    else if (load.wasmPaths) {
      const { wasm, mjs } = load.wasmPaths;
      load.wasmPaths = { ...(wasm ? { wasm: absolute(String(wasm)) } : {}), ...(mjs ? { mjs: absolute(String(mjs)) } : {}) };
    }
    try {
      client.info = (await client.call({ op: "load", options: load, progress: true }, (r) => {
        if (!("event" in r) || r.event !== "progress") return;
        if (r.progress.file === "encoder" && r.progress.total > 0 && r.progress.loaded >= r.progress.total) downloaded = true;
        onProgress?.(r.progress);
      })) as LoadedInfo;
    } catch (e) {
      client.terminate();
      // an error before the model arrived is about the download, not about starting the model
      throw downloaded ? e : new DownloadFailed(e);
    }
    return client;
  }

  /** @internal */
  call(message: Send, event?: (r: Reply) => void, transfer: Transferable[] = []): Promise<unknown> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, event ? { resolve, reject, event } : { resolve, reject });
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  /** The model's language; see KiriASR.language. */
  get language(): Language | null {
    return this.info.language;
  }
  /** What stands between two segments: nothing in Chinese, a space in the other languages. */
  get separator(): string {
    return this.info.separator;
  }
  get decodingMethod(): string {
    return this.info.decodingMethod;
  }
  get endpointing(): boolean {
    return this.info.endpointing;
  }
  get hotwordsScore(): number {
    return this.info.hotwordsScore;
  }
  get hotwords(): [string, number][] {
    return this.info.hotwords;
  }
  get skippedHotwords(): string[] {
    return this.info.skippedHotwords;
  }

  /** A new live stream; see KiriASR.createStream(). */
  async createStream(options: StreamOptions = {}): Promise<WorkerStream> {
    const hotwords = options.hotwords === null || options.hotwords === undefined || typeof options.hotwords === "string"
      ? options.hotwords
      : [...options.hotwords];
    const r = (await this.call({ op: "createStream", options: { ...options, hotwords } })) as { stream: number; skippedHotwords: string[] };
    return new WorkerStream(this, r.stream, r.skippedHotwords);
  }

  /**
   * Transcribe an audio file (File, Blob or ArrayBuffer; decoded on the page) or an array
   * of samples together with `sampleRate`.
   */
  async transcribe(audio: AudioInput | Blob | ArrayBuffer, options: TranscribeOptions = {}): Promise<Result> {
    let samples: Float32Array;
    let sampleRate: number;
    let own = false;
    if (audio instanceof ArrayBuffer || (typeof Blob !== "undefined" && audio instanceof Blob)) {
      ({ samples, sampleRate } = await decodeAudio(audio));
      own = true;                               // nobody else holds these samples: move them, do not copy
    } else {
      if (options.sampleRate === undefined) throw new Error("sampleRate is required when passing samples instead of a file");
      samples = toMonoFloat32(audio as AudioInput);
      sampleRate = options.sampleRate;
    }
    const onPartial = options.onPartial;
    return (await this.call(
      { op: "transcribe", samples, sampleRate, chunkSeconds: options.chunkSeconds, partials: Boolean(onPartial), words: Boolean(options.words) },
      (r) => {
        if ("event" in r && r.event === "partial") onPartial?.(r.text);
      },
      own && samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength ? [samples.buffer as ArrayBuffer] : [],
    )) as Result;
  }

  /** Frees the model and stops the worker (if this object started it). */
  terminate(): void {
    const error = new Error("The recognition worker was stopped");
    for (const p of this.pending.values()) p.reject(error);
    this.pending.clear();
    if (this.ownWorker) this.worker.terminate();
    else this.worker.postMessage({ id: 0, op: "release" } satisfies Request);
  }
}
