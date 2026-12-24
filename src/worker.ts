/**
 * The recognition worker: runs a KiriASR off the main thread. Start it as a module worker
 * and talk to it through KiriASRWorker (worker-client.ts).
 */
import type { DownloadProgress } from "./loader.js";
import { KiriASR, type Stream } from "./recognizer.js";
import type { LoadedInfo, Reply, Request, StreamState } from "./worker-protocol.js";

interface WorkerScope {
  onmessage: ((e: { data: Request }) => void) | null;
  postMessage(message: Reply): void;
}

const scope = globalThis as unknown as WorkerScope;
let asr: KiriASR | null = null;
const streams = new Map<number, Stream>();
/** The last few finished streams, kept so their word timestamps can still be asked for. */
const finished = new Map<number, Stream>();
const KEEP_FINISHED = 8;
let nextStream = 1;

function need(): KiriASR {
  if (!asr) throw new Error("The model is not loaded");
  return asr;
}

function streamOf(id: number): Stream {
  const s = streams.get(id);
  if (!s) throw new Error("Unknown or closed stream");
  return s;
}

// tokens are sent once, with the finished stream: sending them after every piece of audio would be slow
const stateOf = (s: Stream): StreamState => ({
  text: s.text, partial: s.partial, duration: s.duration, finished: s.isFinished,
  segments: s.isFinished ? s.segments : s.segments.map((seg) => ({ ...seg, tokens: [] })),
});

async function handle(m: Request): Promise<unknown> {
  switch (m.op) {
    case "load": {
      if (asr) await asr.release();
      streams.clear();
      finished.clear();
      asr = null;
      const options = m.progress
        ? { ...m.options, onProgress: (progress: DownloadProgress) => scope.postMessage({ id: m.id, event: "progress", progress }) }
        : m.options;
      asr = await KiriASR.load(options);
      const info: LoadedInfo = {
        language: asr.language, separator: asr.separator,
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
      finished.set(m.stream, s);
      if (finished.size > KEEP_FINISHED) finished.delete(finished.keys().next().value as number);
      return stateOf(s);
    }
    case "closeStream":
      streams.delete(m.stream);
      finished.delete(m.stream);
      return null;
    case "words": {
      const s = streams.get(m.stream) ?? finished.get(m.stream);
      if (!s) throw new Error("This stream is no longer kept in the worker; its word timestamps are gone");
      return s.words();
    }
    case "transcribe":
      return need().transcribe(m.samples, {
        sampleRate: m.sampleRate,
        chunkSeconds: m.chunkSeconds,
        words: m.words,
        onPartial: m.partials ? (text: string) => scope.postMessage({ id: m.id, event: "partial", text }) : undefined,
      });
    case "release":
      streams.clear();
      finished.clear();
      if (asr) await asr.release();
      asr = null;
      return null;
  }
}

// With more than one thread, onnxruntime-web starts its thread workers from the script it is
// part of, which in the bundled build is this file. Those workers are named "em-pthread"
// and must be left to onnxruntime: only a worker started by KiriASRWorker listens here.
if ((globalThis as { name?: string }).name !== "em-pthread") {
  scope.onmessage = (e) => {
    const m = e.data;
    handle(m).then(
      (result) => scope.postMessage({ id: m.id, ok: true, result }),
      (error: unknown) => scope.postMessage({ id: m.id, ok: false, error: error instanceof Error ? error.message : String(error) }),
    );
  };
}
