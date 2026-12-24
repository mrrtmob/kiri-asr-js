/** Finding and downloading the model files. Uses only `fetch` (and, on request, the Cache API). */
import { DEFAULT_LANGUAGE, LANGUAGES, LANGUAGE_CODES, languageCode } from "./languages.js";
/** The Kiri ASR community model on the Hugging Face Hub. */
export const DEFAULT_MODEL_URL = "https://huggingface.co/kiritts/kiri-asr-medium/resolve/main/";
/** File names in a model folder for the chosen precision. */
export function modelFileNames(precision = "fp32") {
    if (precision !== "int8" && precision !== "fp32") {
        throw new Error(`precision must be 'int8' or 'fp32', got ${JSON.stringify(precision)}`);
    }
    const ext = precision === "int8" ? ".int8.onnx" : ".onnx";
    return { encoder: `encoder${ext}`, decoder: `decoder${ext}`, joiner: `joiner${ext}`, tokens: "tokens.txt", bpeModel: "bpe.model" };
}
export function isModelFiles(model) {
    return typeof model === "object" && model !== null && !(model instanceof URL) && "encoder" in model;
}
/**
 * undefined -> the default model; a base URL -> the standard file names under it;
 * an object -> those files. The second value says whether bpe.model may be missing.
 */
export function resolveModelFiles(model, precision = "fp32") {
    const names = modelFileNames(precision);
    if (isModelFiles(model)) {
        for (const part of ["encoder", "decoder", "joiner", "tokens"]) {
            if (!model[part])
                throw new Error(`model.${part} is missing`);
        }
        return { files: model, bpeOptional: false };
    }
    let base = model === null || model === undefined || model === "" ? DEFAULT_MODEL_URL : String(model);
    if (!base.endsWith("/"))
        base += "/";
    const files = { config: base + "config.json" };
    for (const key of Object.keys(names))
        files[key] = base + names[key];
    return { files, bpeOptional: true };
}
class Progress {
    callback;
    loaded = new Map();
    total = new Map();
    constructor(callback) {
        this.callback = callback;
    }
    report(file, url, loaded, total) {
        if (!this.callback)
            return;
        this.loaded.set(file, loaded);
        this.total.set(file, Math.max(total, loaded));
        let loadedAll = 0;
        let totalAll = 0;
        for (const v of this.loaded.values())
            loadedAll += v;
        for (const v of this.total.values())
            totalAll += v;
        this.callback({ file, url, loaded, total, loadedAll, totalAll });
    }
}
async function readBody(response, onChunk) {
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
        if (done)
            break;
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
    url;
    status;
    constructor(url, status, statusText) {
        super(`Could not download ${url}: HTTP ${status}${statusText ? " " + statusText : ""}`);
        this.url = url;
        this.status = status;
        this.name = "DownloadError";
    }
}
async function fetchOne(source, file, progress, o) {
    if (file === "config")
        progress = new Progress(); // a few hundred bytes: not worth reporting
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
    let store = null;
    if (cacheName && typeof caches !== "undefined") {
        try {
            store = await caches.open(cacheName);
            const hit = await store.match(url);
            if (hit)
                return await readBody(hit, (loaded, total) => progress.report(file, url, loaded, total));
        }
        catch {
            store = null; // no cache storage here (e.g. a private window): download as usual
        }
    }
    const response = await fetch(url, o.fetchOptions);
    if (!response.ok)
        throw new DownloadError(url, response.status, response.statusText);
    const bytes = await readBody(response, (loaded, total) => progress.report(file, url, loaded, total));
    if (store) {
        try {
            const copy = new Uint8Array(bytes); // an own buffer: the caller may hand `bytes` to a worker
            await store.put(url, new Response(copy, { headers: { "content-length": String(copy.length) } }));
        }
        catch {
            // over quota or not allowed: the model still works, it is just not kept
        }
    }
    return bytes;
}
const parseConfig = (bytes) => {
    try {
        const value = JSON.parse(new TextDecoder("utf-8").decode(bytes));
        return typeof value === "object" && value !== null ? value : null;
    }
    catch {
        return null; // e.g. a page a server sends for every unknown address
    }
};
const withSlash = (url) => (url.endsWith("/") ? url : url + "/");
/** The config.json of a model folder, or null if it has none. */
async function folderConfig(folder, o) {
    try {
        return parseConfig(await fetchOne(folder + "config.json", "config", new Progress(), o));
    }
    catch {
        return null;
    }
}
/** Whether there is a model at this URL: its tokens.txt is there and is one. */
async function hasModel(folder, o) {
    try {
        const tokens = await fetchOne(folder + "tokens.txt", "config", new Progress(), o);
        return /^\S+ 0\r?\n/.test(new TextDecoder("utf-8").decode(tokens.subarray(0, 100)));
    }
    catch (e) {
        if (e instanceof DownloadError && (e.status === 404 || e.status === 403))
            return false;
        throw e; // offline, a server error: not the same as "no such language"
    }
}
async function languageFolder(base, language, o) {
    for (const name of LANGUAGES[language].folders) {
        if (await hasModel(`${base}${name}/`, o))
            return `${base}${name}/`;
    }
    return null;
}
/**
 * Where the model of a language is. `model` is the URL of a folder that holds one model, a
 * folder per language (km, en, zh, vn), or both: a language without its own folder uses the
 * model at the top if that model knows it. Without a language: the model at the top, or
 * Khmer if there are only language folders.
 */
export async function resolveLanguage(model, language, o = {}) {
    const base = withSlash(model === null || model === undefined || model === "" ? DEFAULT_MODEL_URL : String(model));
    const code = language ? languageCode(language) : null;
    if (code === null || code === DEFAULT_LANGUAGE) {
        // the model at the top first: that is Khmer, and where it has always been
        if (await hasModel(base, o)) {
            const known = code && (await folderConfig(base, o))?.languages;
            if (!known || known.includes(code))
                return { model: base, language: code };
        }
        const folder = await languageFolder(base, DEFAULT_LANGUAGE, o);
        if (folder)
            return { model: folder, language: DEFAULT_LANGUAGE };
        if (code === null)
            return { model: base, language: null }; // the download says what is missing
        throw new Error(`No ${LANGUAGES[code].name} model in ${base}`);
    }
    const folder = await languageFolder(base, code, o);
    if (folder)
        return { model: folder, language: code };
    const known = (await folderConfig(base, o))?.languages;
    if (known ? known.includes(code) : await hasModel(base, o))
        return { model: base, language: code };
    throw new Error(`No ${LANGUAGES[code].name} model in ${base}${known ? ` (it has: ${known.join(", ")})` : ""}`);
}
/**
 * The languages that have a model of their own under a URL (left out: the default model).
 * On the Hugging Face Hub this is one request; elsewhere each folder is tried.
 */
export async function availableLanguages(model, o = {}) {
    const base = withSlash(model ? String(model) : DEFAULT_MODEL_URL);
    const hub = /^https:\/\/huggingface\.co\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.*?)\/?$/.exec(base);
    if (hub) {
        const [, repo, revision, path] = hub;
        const url = `https://huggingface.co/api/models/${repo}/tree/${revision}${path ? "/" + path : ""}`;
        const response = await fetch(url, o.fetchOptions);
        if (!response.ok)
            throw new DownloadError(url, response.status, response.statusText);
        const entries = (await response.json());
        const names = new Set(entries.filter((e) => e.type === "directory").map((e) => e.path.split("/").pop()));
        return LANGUAGE_CODES.filter((c) => LANGUAGES[c].folders.some((name) => names.has(name)));
    }
    const folders = await Promise.all(LANGUAGE_CODES.map((c) => languageFolder(base, c, o)));
    return LANGUAGE_CODES.filter((_, i) => folders[i] !== null);
}
/**
 * Downloads (or takes) every file of a model. bpe.model is only fetched when `needBpe` is
 * set; when `bpeOptional`, a missing bpe.model is not an error.
 */
export async function fetchModel(files, o = {}) {
    const progress = new Progress(o.onProgress);
    // The Hugging Face Hub counts a model download by requests for the repo's config.json, so ask for it too
    const repo = typeof files.tokens === "string" && /^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/resolve\/[^/]+\//.exec(files.tokens);
    if (repo && typeof fetch === "function")
        void fetch(repo[0] + "config.json").catch(() => undefined);
    const config = async () => {
        if (!files.config)
            return {};
        try {
            return parseConfig(await fetchOne(files.config, "config", progress, o)) ?? {};
        }
        catch {
            return {}; // older model folders have none
        }
    };
    const bpe = async () => {
        if (!o.needBpe || !files.bpeModel)
            return null;
        try {
            return await fetchOne(files.bpeModel, "bpeModel", progress, o);
        }
        catch (e) {
            if (o.bpeOptional && e instanceof DownloadError)
                return null;
            throw e;
        }
    };
    const [encoder, decoder, joiner, tokens, bpeModel, settings] = await Promise.all([
        fetchOne(files.encoder, "encoder", progress, o),
        fetchOne(files.decoder, "decoder", progress, o),
        fetchOne(files.joiner, "joiner", progress, o),
        fetchOne(files.tokens, "tokens", progress, o),
        bpe(),
        config(),
    ]);
    return { encoder, decoder, joiner, tokens: new TextDecoder("utf-8").decode(tokens), bpeModel, config: settings };
}
//# sourceMappingURL=loader.js.map