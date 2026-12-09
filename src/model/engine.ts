/**
 * Streaming transducer recognition on onnxruntime.
 *
 * The model is three ONNX files:
 *   encoder  feature frames + its own memory of the past -> one vector per 40 ms of audio
 *   decoder  the last two output tokens                  -> a vector summarising them
 *   joiner   encoder vector + decoder vector             -> a score for every token and for "nothing"
 *
 * A stream is decoded one encoder chunk at a time (the chunk length is fixed in the model
 * file), so text is available while audio is still arriving.
 *
 * Nothing here touches the DOM: it runs in a page, in a Web Worker and in Node.
 */
import type * as OrtTypes from "onnxruntime-web";
import { NUM_MEL, SAMPLE_RATE, OnlineFbank } from "./features.js";
import type { ContextGraph, ContextNode } from "./hotwords.js";
import { readOnnxInfo, type OnnxValueInfo } from "./onnx-meta.js";
import { Resampler } from "./resample.js";
import { strip } from "../text.js";

/** Token id of "nothing on this frame". */
export const BLANK = 0;
/** Seconds of audio in one encoder output frame. */
export const FRAME_SECONDS = 0.04;

export type DecodingMethod = "greedy_search" | "modified_beam_search";

/** The parts of an onnxruntime JavaScript package the engine uses (onnxruntime-web, onnxruntime-node). */
export type OrtRuntime = Pick<typeof OrtTypes, "InferenceSession" | "Tensor">;

const f32 = Math.fround;

function logAddExp(a: number, b: number): number {
  if (a === b) return a + Math.LN2;
  const d = a - b;
  if (d > 0) return a + Math.log1p(Math.exp(-d));
  if (d <= 0) return b + Math.log1p(Math.exp(d));
  return NaN;
}

/** The token list of a tokens.txt file ("piece id" per line), in id order. */
export function loadTokens(text: string): string[] {
  const table = new Map<number, string>();
  let max = -1;
  for (const line of text.split(/\r\n|\r|\n/)) {
    if (!line) continue;
    const at = line.lastIndexOf(" ");
    if (at < 0) throw new Error(`tokens.txt: cannot read the line ${JSON.stringify(line)}`);
    const idx = Number.parseInt(line.slice(at + 1), 10);
    if (!Number.isInteger(idx)) throw new Error(`tokens.txt: cannot read the line ${JSON.stringify(line)}`);
    table.set(idx, line.slice(0, at));
    if (idx > max) max = idx;
  }
  if (max < 0) throw new Error("tokens.txt is empty");
  return Array.from({ length: max + 1 }, (_, i) => table.get(i) ?? "");
}

/** One hypothesis of a stream. */
export interface Hypothesis {
  /** Context padding followed by the tokens written so far. */
  tokens: number[];
  logProb: number;
  /** Blank frames since the last token. */
  trailing: number;
  /** Position in the hotword graph, or null without hotwords. */
  state: ContextNode | null;
  /** The encoder frame each token was written on, counted from the stream start. */
  frames: number[];
}

/** State of one audio stream: buffered features, encoder memory, hypotheses. */
export class EngineStream {
  /** Hotwords of this stream; by default the ones the recogniser was created with. */
  readonly contextGraph: ContextGraph | null;
  private resampler: Resampler | null = null;
  private readonly fbank = new OnlineFbank();
  /** Feature frames not yet given to the encoder. */
  frames: Float32Array[] = [];
  encStates: Record<string, OrtTypes.Tensor>;
  inputDone = false;
  hyps = new Map<string, Hypothesis>();
  framesDecoded = 0;
  /** Encoder frames decoded since the stream began (never reset). */
  framesTotal = 0;

  constructor(private readonly rec: Recognizer, contextGraph?: ContextGraph | null) {
    this.contextGraph = contextGraph === undefined ? rec.contextGraph : contextGraph;
    this.encStates = rec.initialStates();
    this.resetDecoding();
  }

  /** Start a new segment. The encoder keeps its memory of the audio so far. */
  resetDecoding(): void {
    // "no token yet" is -1 (the decoder ignores it), followed by one blank: as in training
    const ctx: number[] = new Array<number>(this.rec.contextSize - 1).fill(-1);
    ctx.push(BLANK);
    const graph = this.contextGraph;
    this.hyps = new Map([[ctx.join(","), { tokens: ctx, logProb: 0.0, trailing: 0, state: graph ? graph.root : null, frames: [] }]]);
    this.framesDecoded = 0;
  }

  acceptWaveform(sampleRate: number, samples: Float32Array): void {
    let x = samples;
    if (sampleRate !== SAMPLE_RATE) {
      if (this.resampler === null) this.resampler = new Resampler(sampleRate, SAMPLE_RATE);
      x = this.resampler.feed(x);
    }
    this.push(this.fbank.feed(x));
  }

  inputFinished(): void {
    if (this.inputDone) return;
    if (this.resampler !== null) this.push(this.fbank.feed(this.resampler.flush()));
    this.push(this.fbank.flush());
    this.inputDone = true;
  }

  private push(feats: Float32Array): void {
    for (let i = 0; i < feats.length; i += NUM_MEL) this.frames.push(feats.subarray(i, i + NUM_MEL));
  }

  /** The most likely hypothesis. A bonus held for a hotword that was never finished does not count. */
  best(): Hypothesis {
    let best: Hypothesis | undefined;
    let bestValue = -Infinity;
    for (const h of this.hyps.values()) {
      const value = h.logProb - (h.state !== null ? h.state.total : 0.0);
      if (best === undefined || value > bestValue) {
        best = h;
        bestValue = value;
      }
    }
    return best!;
  }
}

export interface RecognizerOptions {
  /** The onnxruntime package to run on, e.g. `import * as ort from "onnxruntime-web/wasm"`. */
  ort: OrtRuntime;
  /** Bytes of the three model files. */
  encoder: Uint8Array;
  decoder: Uint8Array;
  joiner: Uint8Array;
  /** Contents of tokens.txt, or the token list in id order. */
  tokens: string | readonly string[];
  numThreads?: number;
  decodingMethod?: DecodingMethod;
  blankPenalty?: number;
  maxActivePaths?: number;
  enableEndpointDetection?: boolean;
  rule1MinTrailingSilence?: number;
  rule2MinTrailingSilence?: number;
  rule3MinUtteranceLength?: number;
  contextGraph?: ContextGraph | null;
  /** Extra onnxruntime session options (merged over the defaults). */
  sessionOptions?: OrtTypes.InferenceSession.SessionOptions;
}

export class Recognizer {
  /** Feature frames the encoder reads per call. */
  readonly chunkFrames: number;
  /** ... of which this many are new. */
  readonly chunkShift: number;
  readonly contextSize: number;
  readonly tokens: string[];
  readonly decodingMethod: DecodingMethod;
  readonly blankPenalty: number;
  readonly maxActivePaths: number;
  readonly endpointing: boolean;
  readonly rule1: number;
  readonly rule2: number;
  readonly rule3: number;
  readonly contextGraph: ContextGraph | null;
  /** The encoder's custom metadata, as stored in the model file. */
  readonly metadata: Record<string, string>;
  private readonly decCache = new Map<string, Float32Array>();
  private readonly stateInputs: OnnxValueInfo[];
  private readonly encOutputs: readonly string[];
  private readonly decOutput: string;
  private readonly joinerOutput: string;

  private constructor(
    private readonly ort: OrtRuntime,
    private readonly encoder: OrtTypes.InferenceSession,
    private readonly decoder: OrtTypes.InferenceSession,
    private readonly joiner: OrtTypes.InferenceSession,
    encoderInputs: OnnxValueInfo[],
    metadata: Record<string, string>,
    contextSize: number,
    o: RecognizerOptions,
  ) {
    this.metadata = metadata;
    const T = Number.parseInt(metadata["T"] ?? "", 10);
    const shift = Number.parseInt(metadata["decode_chunk_len"] ?? "", 10);
    if (!Number.isInteger(T) || !Number.isInteger(shift)) {
      const missing = Number.isInteger(T) ? "decode_chunk_len" : "T";
      throw new Error(`the encoder is not a streaming Kiri ASR encoder (missing '${missing}' in its metadata)`);
    }
    this.chunkFrames = T;
    this.chunkShift = shift;
    this.stateInputs = encoderInputs.filter((i) => i.name !== "x");
    this.encOutputs = encoder.outputNames;
    this.decOutput = decoder.outputNames[0]!;
    this.joinerOutput = joiner.outputNames[0]!;
    this.contextSize = contextSize;
    this.tokens = typeof o.tokens === "string" ? loadTokens(o.tokens) : [...o.tokens];
    this.decodingMethod = o.decodingMethod ?? "greedy_search";
    this.blankPenalty = Number(o.blankPenalty ?? 0.0);
    this.maxActivePaths = Math.trunc(o.maxActivePaths ?? 4);
    this.endpointing = Boolean(o.enableEndpointDetection);
    this.rule1 = o.rule1MinTrailingSilence ?? 2.4;
    this.rule2 = o.rule2MinTrailingSilence ?? 1.2;
    this.rule3 = o.rule3MinUtteranceLength ?? 20.0;
    this.contextGraph = o.contextGraph ?? null;
  }

  static async create(o: RecognizerOptions): Promise<Recognizer> {
    const method = o.decodingMethod ?? "greedy_search";
    if (method !== "greedy_search" && method !== "modified_beam_search") {
      throw new Error(`decodingMethod must be 'greedy_search' or 'modified_beam_search', got ${JSON.stringify(method)}`);
    }
    if (o.contextGraph && method !== "modified_beam_search") {
      throw new Error("hotwords need decodingMethod='modified_beam_search'");
    }
    // The custom metadata (T, decode_chunk_len) is not exposed by onnxruntime-web, and the
    // input shapes only by recent versions: both are read from the file itself.
    const encInfo = readOnnxInfo(o.encoder);
    const decInfo = readOnnxInfo(o.decoder);
    const contextSize = Number(decInfo.inputs[0]?.shape[1]);
    if (!Number.isInteger(contextSize) || contextSize < 1) {
      throw new Error("cannot read the context size from the decoder's input shape");
    }
    const options: OrtTypes.InferenceSession.SessionOptions = {
      intraOpNumThreads: Math.max(1, Math.trunc(o.numThreads ?? 1)),
      interOpNumThreads: 1,
      logSeverityLevel: 3,
      ...o.sessionOptions,
    };
    const { InferenceSession } = o.ort;
    const encoder = await InferenceSession.create(o.encoder, options);
    const decoder = await InferenceSession.create(o.decoder, options);
    const joiner = await InferenceSession.create(o.joiner, options);
    return new Recognizer(o.ort, encoder, decoder, joiner, encInfo.inputs, encInfo.metadata, contextSize, o);
  }

  /** Frees the three onnxruntime sessions. The recogniser cannot be used afterwards. */
  async release(): Promise<void> {
    await Promise.all([this.encoder.release(), this.decoder.release(), this.joiner.release()]);
    this.decCache.clear();
  }

  // ---- model calls ------------------------------------------------------------
  /** The encoder's memory starts as zeros (shapes come from the model file). */
  initialStates(): Record<string, OrtTypes.Tensor> {
    const states: Record<string, OrtTypes.Tensor> = {};
    for (const input of this.stateInputs) {
      const dims = input.shape.map((d) => (typeof d === "string" ? 1 : d));
      const size = dims.reduce((a, b) => a * b, 1);
      states[input.name] = input.type.includes("int64")
        ? new this.ort.Tensor("int64", new BigInt64Array(size), dims)
        : new this.ort.Tensor("float32", new Float32Array(size), dims);
    }
    return states;
  }

  private async decoderOut(tokens: number[]): Promise<Float32Array> {
    const context = tokens.slice(-this.contextSize);
    const key = context.join(",");
    let v = this.decCache.get(key);
    if (v === undefined) {
      const y = new this.ort.Tensor("int64", BigInt64Array.from(context, (t) => BigInt(t)), [1, this.contextSize]);
      const out = await this.decoder.run({ y });
      v = Float32Array.from(out[this.decOutput]!.data as Float32Array);
      if (this.decCache.size > 20000) this.decCache.clear();
      this.decCache.set(key, v);
    }
    return v;
  }

  /** encFrame [D], dec: N vectors -> logits [N * vocab] (a fresh array). */
  private async joinerLogits(encFrame: Float32Array, dec: Float32Array[]): Promise<Float32Array> {
    const n = dec.length;
    const enc = new Float32Array(n * encFrame.length);
    const width = dec[0]!.length;
    const decoderOut = new Float32Array(n * width);
    for (let i = 0; i < n; i++) {
      enc.set(encFrame, i * encFrame.length);
      decoderOut.set(dec[i]!, i * width);
    }
    const out = await this.joiner.run({
      encoder_out: new this.ort.Tensor("float32", enc, [n, encFrame.length]),
      decoder_out: new this.ort.Tensor("float32", decoderOut, [n, width]),
    });
    return out[this.joinerOutput]!.data as Float32Array;
  }

  // ---- the stream API -----------------------------------------------------------
  /** contextGraph: left out = the recogniser's hotwords; null = none for this stream. */
  createStream(contextGraph?: ContextGraph | null): EngineStream {
    if (contextGraph && this.decodingMethod !== "modified_beam_search") {
      throw new Error("hotwords need decodingMethod='modified_beam_search'");
    }
    return new EngineStream(this, contextGraph);
  }

  isReady(s: EngineStream): boolean {
    return s.frames.length >= this.chunkFrames;
  }

  /** Run the encoder on one chunk and decode the frames it returns. */
  async decodeStream(s: EngineStream): Promise<void> {
    const x = new Float32Array(this.chunkFrames * NUM_MEL);
    for (let i = 0; i < this.chunkFrames; i++) x.set(s.frames[i]!, i * NUM_MEL);
    s.frames = s.frames.slice(this.chunkShift);
    const out = await this.encoder.run({ ...s.encStates, x: new this.ort.Tensor("float32", x, [1, this.chunkFrames, NUM_MEL]) });
    const states: Record<string, OrtTypes.Tensor> = {};
    for (const name of this.encOutputs.slice(1)) states[name.slice("new_".length)] = out[name]!;
    s.encStates = states;
    const encOut = out[this.encOutputs[0]!]!;
    const data = encOut.data as Float32Array;
    const numFrames = encOut.dims[1]!;
    const dim = encOut.dims[2]!;
    const greedy = this.decodingMethod === "greedy_search";
    for (let t = 0; t < numFrames; t++) {
      const frame = data.subarray(t * dim, (t + 1) * dim);
      if (greedy) await this.greedyStep(s, frame);
      else await this.beamStep(s, frame);
      s.framesDecoded += 1;
      s.framesTotal += 1;
    }
  }

  private async greedyStep(s: EngineStream, frame: Float32Array): Promise<void> {
    const [key, hyp] = s.hyps.entries().next().value as [string, Hypothesis];
    const logits = await this.joinerLogits(frame, [await this.decoderOut(hyp.tokens)]);
    if (this.blankPenalty) logits[BLANK] = logits[BLANK]! - this.blankPenalty;
    let y = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i]! > logits[y]!) y = i;
    if (y === BLANK) {
      s.hyps = new Map([[key, { tokens: hyp.tokens, logProb: hyp.logProb, trailing: hyp.trailing + 1, state: null, frames: hyp.frames }]]);
    } else {
      const tokens = [...hyp.tokens, y];
      s.hyps = new Map([[tokens.join(","), { tokens, logProb: hyp.logProb, trailing: 0, state: null, frames: [...hyp.frames, s.framesTotal] }]]);
    }
  }

  /** Keep the best few hypotheses; each may add at most one token per frame. */
  private async beamStep(s: EngineStream, frame: Float32Array): Promise<void> {
    const hyps = [...s.hyps.values()];
    const dec: Float32Array[] = [];
    for (const h of hyps) dec.push(await this.decoderOut(h.tokens));
    const scores = await this.joinerLogits(frame, dec);
    const vocab = scores.length / hyps.length;
    // log-softmax of every row plus the log prob of its hypothesis, in single precision as numpy does
    for (let h = 0; h < hyps.length; h++) {
      const row = h * vocab;
      if (this.blankPenalty) scores[row + BLANK] = scores[row + BLANK]! - this.blankPenalty;
      let max = -Infinity;
      for (let i = 0; i < vocab; i++) if (scores[row + i]! > max) max = scores[row + i]!;
      let sum = 0;
      for (let i = 0; i < vocab; i++) sum += f32(Math.exp(f32(scores[row + i]! - max)));
      const logSum = f32(Math.log(f32(sum)));
      const lp = f32(hyps[h]!.logProb);
      for (let i = 0; i < vocab; i++) scores[row + i] = f32(f32(scores[row + i]! - max) - logSum) + lp;
    }
    // the n best (hypothesis, token) pairs, best first
    const n = Math.min(this.maxActivePaths, scores.length);
    const top: number[] = [];
    for (let i = 0; i < scores.length; i++) {
      const v = scores[i]!;
      if (top.length === n && !(v > scores[top[n - 1]!]!)) continue;
      let at = top.length;
      while (at > 0 && v > scores[top[at - 1]!]!) at--;
      top.splice(at, 0, i);
      if (top.length > n) top.pop();
    }
    const graph = s.contextGraph;
    const next = new Map<string, Hypothesis>();
    for (const i of top) {
      const hyp = hyps[Math.floor(i / vocab)]!;
      const y = i % vocab;
      let lp: number = scores[i]!;
      let state = hyp.state;
      let tokens: number[];
      let trailing: number;
      let frames = hyp.frames;
      if (y === BLANK) {
        tokens = hyp.tokens;
        trailing = hyp.trailing + 1;
      } else {
        tokens = [...hyp.tokens, y];
        trailing = 0;
        frames = [...hyp.frames, s.framesTotal];
        if (graph !== null) {
          const [bonus, to] = graph.step(state!, y);
          lp += bonus;
          state = to;
        }
      }
      const key = tokens.join(",");
      const old = next.get(key);
      if (old === undefined) next.set(key, { tokens, logProb: lp, trailing, state, frames });
      else {
        // the same text reached two ways: add the probabilities, keep the likelier timing
        next.set(key, {
          tokens, logProb: logAddExp(old.logProb, lp), trailing: Math.min(old.trailing, trailing), state,
          frames: lp > old.logProb ? frames : old.frames,
        });
      }
    }
    s.hyps = next;
  }

  getResult(s: EngineStream): string {
    const toks = s.best().tokens.slice(this.contextSize);
    return strip(toks.map((t) => this.tokens[t] ?? "").join("").replace(/▁/g, " "));
  }

  /**
   * The tokens of the current segment with the time each was written, in seconds from the
   * start of the stream. Joined, the tokens give getResult() ("▁" is a space).
   */
  getTokens(s: EngineStream): [string, number][] {
    const best = s.best();
    return best.tokens.slice(this.contextSize).map((t, i) => [this.tokens[t] ?? "", best.frames[i]! * FRAME_SECONDS]);
  }

  /** A pause long enough to end the segment, or a segment that has run too long. */
  isEndpoint(s: EngineStream): boolean {
    if (!this.endpointing) return false;
    const best = s.best();
    const silence = best.trailing * FRAME_SECONDS;
    const hasText = best.tokens.length > this.contextSize;
    return silence >= this.rule1 || (hasText && silence >= this.rule2) || s.framesDecoded * FRAME_SECONDS >= this.rule3;
  }

  reset(s: EngineStream): void {
    s.resetDecoding();
  }
}
