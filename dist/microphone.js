/**
 * Live audio in the browser: capture from a microphone (or any Web Audio node) and feed
 * a recognition stream. This file uses the Web Audio API; the rest of the library does not.
 */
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
/** The source of the AudioWorklet module, to host yourself and pass as `workletUrl`. */
export const captureWorkletSource = WORKLET_SOURCE;
const loadedWorklets = new WeakMap();
/**
 * Calls `onSamples` with mono Float32Array blocks of everything that flows out of `source`,
 * at the sample rate of its audio context. Works with an AudioContext and with an
 * OfflineAudioContext.
 */
export async function captureAudio(source, onSamples, options = {}) {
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
            if (!url)
                url = blobUrl = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: "text/javascript" }));
            loading = ctx.audioWorklet.addModule(url).finally(() => {
                if (blobUrl)
                    URL.revokeObjectURL(blobUrl);
            });
            loadedWorklets.set(ctx, loading);
        }
        await loading;
        const node = new AudioWorkletNode(ctx, WORKLET_NAME, {
            numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: "explicit",
            channelInterpretation: "speakers", processorOptions: { chunk },
        });
        let flushed = null;
        node.port.onmessage = (e) => {
            if (e.data === "flushed")
                flushed?.();
            else
                onSamples(e.data);
        };
        source.connect(node);
        node.connect(mute);
        return {
            mode: "worklet",
            async stop() {
                await new Promise((resolve) => {
                    flushed = resolve;
                    node.port.postMessage("flush");
                    setTimeout(resolve, 500); // a closed context never answers
                });
                source.disconnect(node);
                node.disconnect();
                mute.disconnect();
                node.port.onmessage = null;
            },
        };
    }
    // older browsers: ScriptProcessorNode, on the main thread
    const node = ctx.createScriptProcessor(4096, 1, 1);
    let buf = new Float32Array(chunk);
    let n = 0;
    const send = () => {
        if (n === 0)
            return;
        onSamples(buf.slice(0, n));
        buf = new Float32Array(chunk);
        n = 0;
    };
    node.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        for (let i = 0; i < input.length; i++) {
            buf[n++] = input[i];
            if (n === chunk)
                send();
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
    stream;
    sampleRate;
    onPartial;
    onError;
    pending = [];
    running = null;
    last = null;
    failed = false;
    constructor(stream, sampleRate, onPartial, onError) {
        this.stream = stream;
        this.sampleRate = sampleRate;
        this.onPartial = onPartial;
        this.onError = onError;
    }
    push(samples) {
        if (this.failed || samples.length === 0)
            return;
        this.pending.push(samples);
        if (!this.running)
            this.running = this.run();
    }
    async run() {
        try {
            while (this.pending.length) {
                const blocks = this.pending;
                this.pending = [];
                let total = 0;
                for (const b of blocks)
                    total += b.length;
                const joined = new Float32Array(total);
                let at = 0;
                for (const b of blocks) {
                    joined.set(b, at);
                    at += b.length;
                }
                this.report(await this.stream.feed(joined, this.sampleRate));
            }
        }
        catch (e) {
            this.failed = true;
            this.pending = [];
            if (this.onError)
                this.onError(e);
            else
                throw e;
        }
        finally {
            this.running = null;
        }
    }
    report(text) {
        if (text !== this.last) {
            this.last = text;
            this.onPartial?.(text);
        }
    }
    /** Resolves when everything pushed so far has been decoded. */
    async drain() {
        while (this.running)
            await this.running;
    }
    /** Decodes what is left, finishes the stream and resolves to the final transcript. */
    async finish() {
        await this.drain();
        const text = await this.stream.finish();
        this.report(text);
        return text;
    }
}
/**
 * Records from the microphone into `stream` (from `asr.createStream()`), reporting the
 * transcript as it grows. Must be called from a page served over HTTPS or from localhost,
 * and the first call should come from a click so the browser lets audio start.
 */
export async function startMicrophone(stream, options = {}) {
    const g = globalThis;
    const Ctx = g.AudioContext ?? g.webkitAudioContext;
    if (!Ctx)
        throw new Error("This browser has no Web Audio API");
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
    const cleanUp = async () => {
        if (ownMedia)
            media.getTracks().forEach((t) => t.stop());
        if (ownContext && ctx.state !== "closed")
            await ctx.close();
    };
    let capture;
    let source;
    const pump = new FeedPump(stream, ctx.sampleRate, options.onPartial, options.onError);
    try {
        if (ctx.state === "suspended")
            await ctx.resume();
        source = ctx.createMediaStreamSource(media);
        capture = await captureAudio(source, (samples) => pump.push(samples), options);
    }
    catch (e) {
        await cleanUp();
        throw e;
    }
    let stopping = null;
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
//# sourceMappingURL=microphone.js.map