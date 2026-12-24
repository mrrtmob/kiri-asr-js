/** Finding and downloading the model files. Uses only `fetch` (and, on request, the Cache API). */
import { type Language } from "./languages.js";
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
    /** The model's config.json. Optional: it says which languages the model knows. */
    config?: ModelSource | null;
}
/** The parts of a model's config.json the library reads. */
export interface ModelConfig {
    /** Codes of the languages the model knows. */
    languages?: string[];
}
/** The Kiri ASR community model on the Hugging Face Hub. */
export declare const DEFAULT_MODEL_URL = "https://huggingface.co/kiritts/kiri-asr-medium/resolve/main/";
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
export declare function modelFileNames(precision?: Precision): Record<ModelFileName, string>;
export declare function isModelFiles(model: unknown): model is ModelFiles;
/**
 * undefined -> the default model; a base URL -> the standard file names under it;
 * an object -> those files. The second value says whether bpe.model may be missing.
 */
export declare function resolveModelFiles(model: string | URL | ModelFiles | null | undefined, precision?: Precision): {
    files: ModelFiles;
    bpeOptional: boolean;
};
/** Thrown when the server answers with an error status. */
export declare class DownloadError extends Error {
    readonly url: string;
    readonly status: number;
    constructor(url: string, status: number, statusText: string);
}
/**
 * Where the model of a language is. `model` is the URL of a folder that holds one model, a
 * folder per language (km, en, zh, vn), or both: a language without its own folder uses the
 * model at the top if that model knows it. Without a language: the model at the top, or
 * Khmer if there are only language folders.
 */
export declare function resolveLanguage(model: string | URL | null | undefined, language: string | null | undefined, o?: FetchOptions): Promise<{
    model: string;
    language: Language | null;
}>;
/**
 * The languages that have a model of their own under a URL (left out: the default model).
 * On the Hugging Face Hub this is one request; elsewhere each folder is tried.
 */
export declare function availableLanguages(model?: string | URL | null, o?: FetchOptions): Promise<Language[]>;
export interface ModelBytes {
    encoder: Uint8Array;
    decoder: Uint8Array;
    joiner: Uint8Array;
    /** Contents of tokens.txt. */
    tokens: string;
    bpeModel: Uint8Array | null;
    /** What config.json says; empty if the model has none. */
    config: ModelConfig;
}
/**
 * Downloads (or takes) every file of a model. bpe.model is only fetched when `needBpe` is
 * set; when `bpeOptional`, a missing bpe.model is not an error.
 */
export declare function fetchModel(files: ModelFiles, o?: FetchOptions & {
    needBpe?: boolean;
    bpeOptional?: boolean;
}): Promise<ModelBytes>;
//# sourceMappingURL=loader.d.ts.map