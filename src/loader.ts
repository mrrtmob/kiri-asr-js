/** Finding and downloading the model files. Uses only `fetch` (and, on request, the Cache API). */

export type Precision = "fp32" | "int8";

/** Where one file comes from: a URL, or its contents. */
export type ModelSource = string | URL | ArrayBuffer | Uint8Array | Blob;

/** The files of a model, given one by one. */
export interface ModelFiles {
  encoder: ModelSource;
  decoder: ModelSource;
  joiner: ModelSource;
  tokens: ModelSource;
  /** The sentencepiece model. Only used for hotwords; without it they are split by the token list alone. */
  bpeModel?: ModelSource | null;
}

/** The Kiri ASR community model on the Hugging Face Hub. */
export const DEFAULT_MODEL_URL = "https://huggingface.co/mrrtmob/kiri-asr-small/resolve/main/";

export type ModelFileName = "encoder" | "decoder" | "joiner" | "tokens" | "bpeModel";

export interface DownloadProgress {
  /** The file this event is about. */
  file: ModelFileName;
  /** Its URL, or "" when its contents were given directly. */
  url: string;
  /** Bytes of this file received so far, and its size (0 if the server does not say). */
  loaded: number;
  total: number;
  /** The same over all files of the model whose size is known so far. */
  loadedAll: number;
  totalAll: number;
}

export interface FetchOptions {
  onProgress?: ((p: DownloadProgress) => void) | undefined;
  /** Passed to fetch(), e.g. headers or credentials for a private host. */
  fetchOptions?: RequestInit | undefined;
  /**
   * Keep downloaded files in the browser's Cache Storage, so the next page load does not
   * download them again. true uses the cache named "kiri-asr"; a string names another one.
   * Files are stored under their URL and are not checked for updates.
   */
  cache?: boolean | string | undefined;
}

/** File names in a model folder for the chosen precision. */
export function modelFileNames(precision: Precision = "fp32"): Record<ModelFileName, string> {
  if (precision !== "int8" && precision !== "fp32") {
    throw new Error(`precision must be 'int8' or 'fp32', got ${JSON.stringify(precision)}`);
  }
  const ext = precision === "int8" ? ".int8.onnx" : ".onnx";
  return { encoder: `encoder${ext}`, decoder: `decoder${ext}`, joiner: `joiner${ext}`, tokens: "tokens.txt", bpeModel: "bpe.model" };
}

function isModelFiles(model: unknown): model is ModelFiles {
  return typeof model === "object" && model !== null && !(model instanceof URL) && "encoder" in model;
}

/**
 * undefined -> the default model; a base URL -> the standard file names under it;
 * an object -> those files. The second value says whether bpe.model may be missing.
 */
export function resolveModelFiles(
  model: string | URL | ModelFiles | null | undefined,
  precision: Precision = "fp32",
): { files: ModelFiles; bpeOptional: boolean } {
  const names = modelFileNames(precision);
  if (isModelFiles(model)) {
    for (const part of ["encoder", "decoder", "joiner", "tokens"] as const) {
      if (!model[part]) throw new Error(`model.${part} is missing`);
    }
    return { files: model, bpeOptional: false };
  }
  let base = model === null || model === undefined || model === "" ? DEFAULT_MODEL_URL : String(model);
  if (!base.endsWith("/")) base += "/";
  const files = {} as Record<ModelFileName, string>;
  for (const key of Object.keys(names) as ModelFileName[]) files[key] = base + names[key];
  return { files, bpeOptional: true };
}

class Progress {
  private readonly loaded = new Map<ModelFileName, number>();
  private readonly total = new Map<ModelFileName, number>();
  constructor(private readonly callback?: (p: DownloadProgress) => void) {}

  report(file: ModelFileName, url: string, loaded: number, total: number): void {
    if (!this.callback) return;
    this.loaded.set(file, loaded);
    this.total.set(file, Math.max(total, loaded));
    let loadedAll = 0;
    let totalAll = 0;
    for (const v of this.loaded.values()) loadedAll += v;
    for (const v of this.total.values()) totalAll += v;
    this.callback({ file, url, loaded, total, loadedAll, totalAll });
  }
}

async function readBody(response: Response, onChunk: (loaded: number, total: number) => void): Promise<Uint8Array> {
  // the size of the body as sent; with a content encoding it is not the size we will read
  const encoded = response.headers.get("content-encoding");
  const total = encoded && encoded !== "identity" ? 0 : Number(response.headers.get("content-length")) || 0;
  if (!response.body) {
    const all = new Uint8Array(await response.arrayBuffer());
    onChunk(all.length, all.length);
    return all;
  }
  const reader = response.body.getReader();
  let out = new Uint8Array(total || 1 << 20);
  let loaded = 0;
  onChunk(0, total);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > out.length) {
      const bigger = new Uint8Array(Math.max(out.length * 2, loaded + value.length));
      bigger.set(out.subarray(0, loaded));
      out = bigger;
    }
    out.set(value, loaded);
    loaded += value.length;
    onChunk(loaded, total);
  }
  return loaded === out.length ? out : out.slice(0, loaded);
}

/** Thrown when the server answers with an error status. */
export class DownloadError extends Error {
  constructor(readonly url: string, readonly status: number, statusText: string) {
    super(`Could not download ${url}: HTTP ${status}${statusText ? " " + statusText : ""}`);
    this.name = "DownloadError";
  }
}

async function fetchOne(source: ModelSource, file: ModelFileName, progress: Progress, o: FetchOptions): Promise<Uint8Array> {
  if (source instanceof Uint8Array) {
    progress.report(file, "", source.length, source.length);
    return source;
  }
  if (source instanceof ArrayBuffer) {
    progress.report(file, "", source.byteLength, source.byteLength);
    return new Uint8Array(source);
  }
  if (typeof Blob !== "undefined" && source instanceof Blob) {
    const bytes = new Uint8Array(await source.arrayBuffer());
    progress.report(file, "", bytes.length, bytes.length);
    return bytes;
  }
  const url = String(source);
  const cacheName = o.cache === true ? "kiri-asr" : o.cache || "";
  let store: Cache | null = null;
  if (cacheName && typeof caches !== "undefined") {
    try {
      store = await caches.open(cacheName);
      const hit = await store.match(url);
      if (hit) return await readBody(hit, (loaded, total) => progress.report(file, url, loaded, total));
    } catch {
      store = null;                       // no cache storage here (e.g. a private window): download as usual
    }
  }
  const response = await fetch(url, o.fetchOptions);
  if (!response.ok) throw new DownloadError(url, response.status, response.statusText);
  const bytes = await readBody(response, (loaded, total) => progress.report(file, url, loaded, total));
  if (store) {
    try {
      const copy = new Uint8Array(bytes);     // an own buffer: the caller may hand `bytes` to a worker
      await store.put(url, new Response(copy, { headers: { "content-length": String(copy.length) } }));
    } catch {
      // over quota or not allowed: the model still works, it is just not kept
    }
  }
  return bytes;
}

export interface ModelBytes {
  encoder: Uint8Array;
  decoder: Uint8Array;
  joiner: Uint8Array;
  /** Contents of tokens.txt. */
  tokens: string;
  bpeModel: Uint8Array | null;
}

/**
 * Downloads (or takes) every file of a model. bpe.model is only fetched when `needBpe` is
 * set; when `bpeOptional`, a missing bpe.model is not an error.
 */
export async function fetchModel(
  files: ModelFiles,
  o: FetchOptions & { needBpe?: boolean; bpeOptional?: boolean } = {},
): Promise<ModelBytes> {
  const progress = new Progress(o.onProgress);
  // The Hugging Face Hub counts a model download by requests for config.json, so ask for it too
  if (typeof files.tokens === "string" && /^https:\/\/huggingface\.co\/.+\/tokens\.txt$/.test(files.tokens) && typeof fetch === "function") {
    void fetch(files.tokens.replace(/tokens\.txt$/, "config.json")).catch(() => undefined);
  }
  const bpe = async (): Promise<Uint8Array | null> => {
    if (!o.needBpe || !files.bpeModel) return null;
    try {
      return await fetchOne(files.bpeModel, "bpeModel", progress, o);
    } catch (e) {
      if (o.bpeOptional && e instanceof DownloadError) return null;
      throw e;
    }
  };
  const [encoder, decoder, joiner, tokens, bpeModel] = await Promise.all([
    fetchOne(files.encoder, "encoder", progress, o),
    fetchOne(files.decoder, "decoder", progress, o),
    fetchOne(files.joiner, "joiner", progress, o),
    fetchOne(files.tokens, "tokens", progress, o),
    bpe(),
  ]);
  return { encoder, decoder, joiner, tokens: new TextDecoder("utf-8").decode(tokens), bpeModel };
}
