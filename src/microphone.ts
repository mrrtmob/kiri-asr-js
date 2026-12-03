/**
 * Live audio in the browser: capture from a microphone (or any Web Audio node) and feed
 * a recognition stream. This file uses the Web Audio API; the rest of the library does not.
 */

/** What the helpers need from a stream: both Stream and WorkerStream fit. */
export interface FeedableStream {
  feed(samples: Float32Array, sampleRate: number): Promise<string>;
  finish(): Promise<string>;
}

// The capture processor, kept as text so no extra file has to be hosted. It mixes its
// input to mono in the audio graph and posts blocks of `chunk` samples.
const WORKLET_NAME = "kiri-asr-capture";
const WORKLET_SOURCE = `
class KiriAsrCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.size = (options.processorOptions && options.processorOptions.chunk) || 1600;
    this.buf = new Float32Array(this.size);
    this.n = 0;
    this.port.onmessage = (e) => {
      if (e.data === "flush") {
        this.send();
        this.port.postMessage("flushed");
      }
    };
  }
  send() {
    if (this.n === 0) return;
    const out = this.buf.slice(0, this.n);
    this.n = 0;
    this.port.postMessage(out, [out.buffer]);
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) {
      for (let i = 0; i < channel.length; i++) {
        this.buf[this.n++] = channel[i];
        if (this.n === this.size) this.send();
      }
    }
    return true;
  }
}
registerProcessor("${WORKLET_NAME}", KiriAsrCapture);
`;

export interface CaptureOptions {
  /** Seconds of audio per block handed to the callback (default 0.1). */
  chunkSeconds?: number;
  /** URL of the capture worklet module, for pages whose CSP forbids blob: URLs. See `captureWorkletSource`. */
  workletUrl?: string;
  /** Use the older ScriptProcessorNode even where AudioWorklet exists. */
  forceScriptProcessor?: boolean;
}

export interface Capture {
  /** "worklet" (AudioWorklet, off the main thread) or "script-processor" (older browsers). */
  readonly mode: "worklet" | "script-processor";
  /** Stops capturing. Samples still on their way are delivered before the promise resolves. */
  stop(): Promise<void>;
}

/** The source of the AudioWorklet module, to host yourself and pass as `workletUrl`. */
export const captureWorkletSource: string = WORKLET_SOURCE;

const loadedWorklets = new WeakMap<BaseAudioContext, Promise<void>>();

/**
 * Calls `onSamples` with mono Float32Array blocks of everything that flows out of `source`,
 * at the sample rate of its audio context. Works with an AudioContext and with an
 * OfflineAudioContext.
 */
export async function captureAudio(source: AudioNode, onSamples: (samples: Float32Array) => void, options: CaptureOptions = {}): Promise<Capture> {
  const ctx = source.context;
  const chunk = Math.max(128, Math.round(ctx.sampleRate * (options.chunkSeconds ?? 0.1)));
  // a muted path to the destination keeps the capture node running in every browser
  const mute = ctx.createGain();
  mute.gain.value = 0;
  mute.connect(ctx.destination);

  if (ctx.audioWorklet && typeof AudioWorkletNode !== "undefined" && !options.forceScriptProcessor) {
    let loading = loadedWorklets.get(ctx);
    if (!loading) {
      let url = options.workletUrl;
      let blobUrl = "";
      if (!url) url = blobUrl = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: "text/javascript" }));
      loading = ctx.audioWorklet.addModule(url).finally(() => {
        if (blobUrl) URL.revokeObjectURL(blobUrl);
      });
      loadedWorklets.set(ctx, loading);
    }
    await loading;
    const node = new AudioWorkletNode(ctx, WORKLET_NAME, {
      numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: "explicit",
      channelInterpretation: "speakers", processorOptions: { chunk },
    });
    let flushed: (() => void) | null = null;
    node.port.onmessage = (e: MessageEvent) => {
      if (e.data === "flushed") flushed?.();
      else onSamples(e.data as Float32Array);
    };
    source.connect(node);
    node.connect(mute);
    return {
      mode: "worklet",
      async stop() {
        await new Promise<void>((resolve) => {
          flushed = resolve;
          node.port.postMessage("flush");
          setTimeout(resolve, 500);            // a closed context never answers
        });
        source.disconnect(node);
        node.disconnect();
        mute.disconnect();
        node.port.onmessage = null;
      },
    };
  }

  // older browsers: ScriptProcessorNode, on the main thread
  const node = (ctx as AudioContext).createScriptProcessor(4096, 1, 1);
  let buf = new Float32Array(chunk);
  let n = 0;
  const send = (): void => {
    if (n === 0) return;
    onSamples(buf.slice(0, n));
    buf = new Float32Array(chunk);
    n = 0;
  };
  node.onaudioprocess = (e: AudioProcessingEvent) => {
    const input = e.inputBuffer.getChannelData(0);
    for (let i = 0; i < input.length; i++) {
      buf[n++] = input[i]!;
      if (n === chunk) send();
    }
  };
  source.connect(node);
  node.connect(mute);
  return {
    mode: "script-processor",
    async stop() {
      send();
      node.onaudioprocess = null;
      source.disconnect(node);
      node.disconnect();
      mute.disconnect();
    },
  };
}

/**
 * Feeds a stream from blocks that arrive faster or slower than they can be decoded: one
 * feed at a time, and blocks that pile up meanwhile are joined into the next one.
 */
export class FeedPump {
  private pending: Float32Array[] = [];
  private running: Promise<void> | null = null;
  private last: string | null = null;
  private failed = false;

  constructor(
    private readonly stream: FeedableStream,
    private readonly sampleRate: number,
    private readonly onPartial?: (text: string) => void,
    private readonly onError?: (error: unknown) => void,
  ) {}

  push(samples: Float32Array): void {
    if (this.failed || samples.length === 0) return;
    this.pending.push(samples);
    if (!this.running) this.running = this.run();
  }

  private async run(): Promise<void> {
    try {
      while (this.pending.length) {
        const blocks = this.pending;
        this.pending = [];
        let total = 0;
        for (const b of blocks) total += b.length;
        const joined = new Float32Array(total);
        let at = 0;
        for (const b of blocks) {
          joined.set(b, at);
          at += b.length;
        }
        this.report(await this.stream.feed(joined, this.sampleRate));
      }
    } catch (e) {
      this.failed = true;
      this.pending = [];
      if (this.onError) this.onError(e);
      else throw e;
    } finally {
      this.running = null;
    }
  }

  private report(text: string): void {
    if (text !== this.last) {
      this.last = text;
      this.onPartial?.(text);
    }
  }

  /** Resolves when everything pushed so far has been decoded. */
  async drain(): Promise<void> {
    while (this.running) await this.running;
  }

  /** Decodes what is left, finishes the stream and resolves to the final transcript. */
  async finish(): Promise<string> {
    await this.drain();
    const text = await this.stream.finish();
    this.report(text);
    return text;
  }
}

export interface MicrophoneOptions extends CaptureOptions {
  /** Called with the transcript so far each time it changes. */
  onPartial?: (text: string) => void;
  /** Called if decoding fails while recording. */
  onError?: (error: unknown) => void;
  /** An audio stream to use instead of asking for the microphone (it is not stopped for you). */
  mediaStream?: MediaStream;
  /** An audio context to use instead of creating one (it is not closed for you). */
  audioContext?: AudioContext;
  /** Extra constraints for getUserMedia, e.g. { deviceId }. */
  constraints?: MediaTrackConstraints;
}

export interface MicrophoneSession {
  /** Sample rate of the captured audio (the recogniser resamples it to 16 kHz). */
  readonly sampleRate: number;
  readonly mode: Capture["mode"];
  readonly mediaStream: MediaStream;
  /** Stops recording, decodes what is left and resolves to the final transcript. */
  stop(): Promise<string>;
}

/**
 * Records from the microphone into `stream` (from `asr.createStream()`), reporting the
 * transcript as it grows. Must be called from a page served over HTTPS or from localhost,
 * and the first call should come from a click so the browser lets audio start.
 */
export async function startMicrophone(stream: FeedableStream, options: MicrophoneOptions = {}): Promise<MicrophoneSession> {
  const g = globalThis as unknown as { AudioContext?: typeof AudioContext; webkitAudioContext?: typeof AudioContext };
  const Ctx = g.AudioContext ?? g.webkitAudioContext;
  if (!Ctx) throw new Error("This browser has no Web Audio API");
  let media = options.mediaStream;
  const ownMedia = !media;
  if (!media) {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("The microphone is not available: the page must be served over HTTPS or from localhost");
    }
    media = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true, ...options.constraints },
    });
  }
  const ctx = options.audioContext ?? new Ctx();
  const ownContext = !options.audioContext;
  const cleanUp = async (): Promise<void> => {
    if (ownMedia) media.getTracks().forEach((t) => t.stop());
    if (ownContext && ctx.state !== "closed") await ctx.close();
  };
  let capture: Capture;
  let source: MediaStreamAudioSourceNode;
  const pump = new FeedPump(stream, ctx.sampleRate, options.onPartial, options.onError);
  try {
    if (ctx.state === "suspended") await ctx.resume();
    source = ctx.createMediaStreamSource(media);
    capture = await captureAudio(source, (samples) => pump.push(samples), options);
  } catch (e) {
    await cleanUp();
    throw e;
  }
  let stopping: Promise<string> | null = null;
  return {
    sampleRate: ctx.sampleRate,
    mode: capture.mode,
    mediaStream: media,
    stop() {
      stopping ??= (async () => {
        await capture.stop();
        source.disconnect();
        await cleanUp();
        return pump.finish();
      })();
      return stopping;
    },
  };
}
