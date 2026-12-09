/** kiri-asr-js: streaming Khmer speech recognition in the browser. */
export { KiriASR, Stream } from "./recognizer.js";
export { KiriASRWorker, WorkerStream } from "./worker-client.js";
export { decodeAudio, parseWav, toMonoFloat32 } from "./audio.js";
export { startMicrophone, captureAudio, FeedPump, captureWorkletSource } from "./microphone.js";
export { DEFAULT_MODEL_URL, DownloadError, fetchModel, modelFileNames, resolveModelFiles } from "./loader.js";
export { normalizeText, cer } from "./text.js";
export { buildWords, MAX_TOKEN_SECONDS } from "./words.js";
export { loadKhmerWords, parseKhmerWords, splitWordsWith, clusters, DEFAULT_KHMER_WORDS_URL } from "./khmer-words.js";
// the engine and its parts, for those who want to build something else on them
export * from "./model/index.js";
//# sourceMappingURL=index.js.map