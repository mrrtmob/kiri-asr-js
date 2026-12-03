import { KiriASR } from "./recognizer.js";
const scope = globalThis;
let asr = null;
const streams = new Map();
let nextStream = 1;
function need() {
    if (!asr)
        throw new Error("The model is not loaded");
    return asr;
}
function streamOf(id) {
    const s = streams.get(id);
    if (!s)
        throw new Error("Unknown or closed stream");
    return s;
}
const stateOf = (s) => ({
    text: s.text, partial: s.partial, segments: s.segments, duration: s.duration, finished: s.isFinished,
});
async function handle(m) {
    switch (m.op) {
        case "load": {
            if (asr)
                await asr.release();
            streams.clear();
            asr = null;
            const options = m.progress
                ? { ...m.options, onProgress: (progress) => scope.postMessage({ id: m.id, event: "progress", progress }) }
                : m.options;
            asr = await KiriASR.load(options);
            const info = {
                decodingMethod: asr.decodingMethod, endpointing: asr.endpointing, hotwordsScore: asr.hotwordsScore,
                hotwords: asr.hotwords, skippedHotwords: asr.skippedHotwords,
            };
            return info;
        }
        case "createStream": {
            const s = need().createStream(m.options);
            const id = nextStream++;
            streams.set(id, s);
            return { stream: id, skippedHotwords: s.skippedHotwords };
        }
        case "feed": {
            const s = streamOf(m.stream);
            await s.feed(m.samples, m.sampleRate);
            return stateOf(s);
        }
        case "finish": {
            const s = streamOf(m.stream);
            await s.finish();
            streams.delete(m.stream);
            return stateOf(s);
        }
        case "closeStream":
            streams.delete(m.stream);
            return null;
        case "transcribe":
            return need().transcribe(m.samples, {
                sampleRate: m.sampleRate,
                chunkSeconds: m.chunkSeconds,
                onPartial: m.partials ? (text) => scope.postMessage({ id: m.id, event: "partial", text }) : undefined,
            });
        case "release":
            streams.clear();
            if (asr)
                await asr.release();
            asr = null;
            return null;
    }
}
// With more than one thread, onnxruntime-web starts its thread workers from the script it is
// part of, which in the bundled build is this file. Those workers are named "em-pthread"
// and must be left to onnxruntime: only a worker started by KiriASRWorker listens here.
if (globalThis.name !== "em-pthread") {
    scope.onmessage = (e) => {
        const m = e.data;
        handle(m).then((result) => scope.postMessage({ id: m.id, ok: true, result }), (error) => scope.postMessage({ id: m.id, ok: false, error: error instanceof Error ? error.message : String(error) }));
    };
}
//# sourceMappingURL=worker.js.map