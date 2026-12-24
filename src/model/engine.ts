/**
 * Streaming transducer recognition on onnxruntime.
 *
 * The model is three ONNX files:
 *   encoder  feature frames + its own memory of the past -> one vector per 40 ms of audio
 *   decoder  the last few output tokens                  -> a vector summarising them
 *   joiner   encoder vector + decoder vector             -> a score for every token and for "nothing"
 *
 * Two things only some models have, both read from the files:
 *   - a decoder with a memory of its own (inputs h and c), which has seen every token so far;
 *   - token durations (a second joiner output): with each token, or "nothing", the model says
 *     how many frames to move on, so it can write several tokens on one frame and skip others.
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
/** For models with durations: move on after this many tokens on one frame. */
const MAX_TOKENS_PER_FRAME = 5;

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

/** Log-softmax of `n` values from `at`, in place, in single precision as numpy does. */
function logSoftmax(scores: Float32Array, at: number, n: number): void {
  let max = -Infinity;
  for (let i = at; i < at + n; i++) if (scores[i]! > max) max = scores[i]!;
  let sum = 0;
  for (let i = at; i < at + n; i++) sum += f32(Math.exp(f32(scores[i]! - max)));
  const logSum = f32(Math.log(f32(sum)));
  for (let i = at; i < at + n; i++) scores[i] = f32(scores[i]! - max) - logSum;
}

/** The positions of the `n` largest of `size` values from `at`, best first. */
function largest(scores: Float32Array, at: number, size: number, n: number): number[] {
  const top: number[] = [];
  for (let i = at; i < at + size; i++) {
    const v = scores[i]!;
    if (top.length === n && !(v > scores[top[n - 1]!]!)) continue;
    let to = top.length;
    while (to > 0 && v > scores[top[to - 1]!]!) to--;
    top.splice(to, 0, i);
    if (top.length > n) top.pop();
  }
  return top;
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

/** A decoder with a memory, after reading `length` tokens. */
interface DecoderMemory {
  length: number;
  out: Float32Array;
  h: OrtTypes.Tensor;
  c: OrtTypes.Tensor;
  /** The memories one token further on that were already computed. */
  next: Map<number, DecoderMemory>;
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
  /** Models with durations: the next encoder frame this hypothesis reads. */
  nextFrame: number;
  /** Models whose decoder has a memory: the memory after all tokens, or all but the last one. */
  memory: DecoderMemory | null;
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
    this.hyps = new Map([[ctx.join(","), {
      tokens: ctx, logProb: 0.0, trailing: 0, state: graph ? graph.root : null, frames: [], nextFrame: this.framesTotal, memory: null,
    }]]);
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
  /** The model says with every token how many frames to move on. */
  readonly hasDurations: boolean;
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
  private readonly durationOutput: string;
  /** Size of the decoder's own memory; 0 = it has none. */
  private readonly memorySize: number;
  private startMemory: DecoderMemory | null = null;

  private constructor(
    private readonly ort: OrtRuntime,
    private readonly encoder: OrtTypes.InferenceSession,
    private readonly decoder: OrtTypes.InferenceSession,
    private readonly joiner: OrtTypes.InferenceSession,
    encoderInputs: OnnxValueInfo[],
    metadata: Record<string, string>,
    contextSize: number,
    memorySize: number,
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
    this.durationOutput = joiner.outputNames[1] ?? "";
    this.hasDurations = this.durationOutput !== "";
    this.memorySize = memorySize;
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
    const memory = decInfo.inputs.find((i) => i.name === "h");
    const memorySize = memory ? Number(memory.shape[1]) : 0;
    if (!Number.isInteger(memorySize)) throw new Error("cannot read the size of the decoder's memory from its input shape");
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
    return new Recognizer(o.ort, encoder, decoder, joiner, encInfo.inputs, encInfo.metadata, contextSize, memorySize, o);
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

  /** The decoder's vector after the tokens of a hypothesis. */
  private async decoderOut(hyp: Hypothesis): Promise<Float32Array> {
    if (this.memorySize) return (await this.remember(hyp)).out;
    const context = hyp.tokens.slice(-this.contextSize);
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

  /** Brings the decoder memory of a hypothesis up to its last token. */
  private async remember(hyp: Hypothesis): Promise<DecoderMemory> {
    const { tokens } = hyp;
    if (hyp.memory === null) {
      // the start of every segment: zeros, moved on by the start context
      if (this.startMemory === null) {
        const zeros = (): OrtTypes.Tensor => new this.ort.Tensor("float32", new Float32Array(this.memorySize), [1, this.memorySize]);
        this.startMemory = await this.decoderStep(tokens.slice(0, this.contextSize), zeros(), zeros(), this.contextSize);
      }
      hyp.memory = { ...this.startMemory, next: new Map() };
    }
    while (hyp.memory.length < tokens.length) {
      const from: DecoderMemory = hyp.memory;
      const y = tokens[from.length]!;
      let to = from.next.get(y);
      if (to === undefined) {
        const length = from.length + 1;
        to = await this.decoderStep(tokens.slice(length - this.contextSize, length), from.h, from.c, length);
        from.next.set(y, to);
      }
      hyp.memory = to;
    }
    return hyp.memory;
  }

  private async decoderStep(context: number[], h: OrtTypes.Tensor, c: OrtTypes.Tensor, length: number): Promise<DecoderMemory> {
    const y = new this.ort.Tensor("int64", BigInt64Array.from(context, (t) => BigInt(t)), [1, this.contextSize]);
    const out = await this.decoder.run({ y, h, c });
    return { length, out: Float32Array.from(out["decoder_out"]!.data as Float32Array), h: out["new_h"]!, c: out["new_c"]!, next: new Map() };
  }

  /** encFrame [D], dec: N vectors -> logits [N * vocab] and, if the model has them, durations [N * D] (fresh arrays). */
  private async join(encFrame: Float32Array, dec: Float32Array[]): Promise<{ logits: Float32Array; durations: Float32Array | null }> {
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
    return {
      logits: out[this.joinerOutput]!.data as Float32Array,
      durations: this.hasDurations ? (out[this.durationOutput]!.data as Float32Array) : null,
    };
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
      if (this.hasDurations) await this.durationStep(s, frame);
      else if (greedy) await this.greedyStep(s, frame);
      else await this.beamStep(s, frame);
      s.framesDecoded += 1;
      s.framesTotal += 1;
    }
  }

  private async greedyStep(s: EngineStream, frame: Float32Array): Promise<void> {
    const [key, hyp] = s.hyps.entries().next().value as [string, Hypothesis];
    const { logits } = await this.join(frame, [await this.decoderOut(hyp)]);
    if (this.blankPenalty) logits[BLANK] = logits[BLANK]! - this.blankPenalty;
    let y = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i]! > logits[y]!) y = i;
    if (y === BLANK) {
      s.hyps = new Map([[key, { ...hyp, trailing: hyp.trailing + 1, state: null }]]);
    } else {
      const tokens = [...hyp.tokens, y];
      s.hyps = new Map([[tokens.join(","), { ...hyp, tokens, trailing: 0, state: null, frames: [...hyp.frames, s.framesTotal] }]]);
    }
  }

  /** Keep the best few hypotheses; each may add at most one token per frame. */
  private async beamStep(s: EngineStream, frame: Float32Array): Promise<void> {
    const hyps = [...s.hyps.values()];
    const dec: Float32Array[] = [];
    for (const h of hyps) dec.push(await this.decoderOut(h));
    const { logits: scores } = await this.join(frame, dec);
    const vocab = scores.length / hyps.length;
    // log-softmax of every row plus the log prob of its hypothesis, in single precision as numpy does
    for (let h = 0; h < hyps.length; h++) {
      const row = h * vocab;
      if (this.blankPenalty) scores[row + BLANK] = scores[row + BLANK]! - this.blankPenalty;
      logSoftmax(scores, row, vocab);
      const lp = f32(hyps[h]!.logProb);
      for (let i = 0; i < vocab; i++) scores[row + i] = scores[row + i]! + lp;
    }
    // the n best (hypothesis, token) pairs, best first
    const top = largest(scores, 0, scores.length, Math.min(this.maxActivePaths, scores.length));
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
      if (old === undefined) next.set(key, { ...hyp, tokens, logProb: lp, trailing, state, frames });
      else {
        // the same text reached two ways: add the probabilities, keep the likelier timing
        next.set(key, {
          ...hyp, tokens, logProb: logAddExp(old.logProb, lp), trailing: Math.min(old.trailing, trailing), state,
          frames: lp > old.logProb ? frames : old.frames,
        });
      }
    }
    s.hyps = next;
  }

  /**
   * One frame for a model with durations. A hypothesis that has jumped past this frame waits;
   * the others choose a token (or nothing) together with how many frames to move on.
   */
  private async durationStep(s: EngineStream, frame: Float32Array): Promise<void> {
    const now = s.framesTotal;
    const beam = this.decodingMethod === "greedy_search" ? 1 : this.maxActivePaths;
    const graph = beam > 1 ? s.contextGraph : null;
    let waiting = new Map<string, Hypothesis>();
    let active = new Map<string, Hypothesis>();
    for (const [key, h] of s.hyps) (h.nextFrame > now ? waiting : active).set(key, h);
    for (let turn = 0; turn < MAX_TOKENS_PER_FRAME && active.size > 0; turn++) {
      const last = turn === MAX_TOKENS_PER_FRAME - 1;
      const hyps = [...active.values()];
      const dec: Float32Array[] = [];
      for (const h of hyps) dec.push(await this.decoderOut(h));
      const { logits, durations } = await this.join(frame, dec);
      const vocab = logits.length / hyps.length;
      const steps = durations!.length / hyps.length;
      const choices: { score: number; hyp: Hypothesis; y: number; d: number }[] = [];
      hyps.forEach((hyp, h) => {
        const row = h * vocab;
        const dur = h * steps;
        if (this.blankPenalty) logits[row + BLANK] = logits[row + BLANK]! - this.blankPenalty;
        logSoftmax(logits, row, vocab);
        logSoftmax(durations!, dur, steps);
        for (const at of largest(logits, row, vocab, Math.min(beam, vocab))) {
          const y = at - row;
          const first = y === BLANK ? 1 : 0;                  // "nothing" always moves on
          const d = largest(durations!, dur + first, steps - first, 1)[0]! - dur;
          choices.push({ score: hyp.logProb + logits[at]! + durations![dur + d]!, hyp, y, d });
        }
      });
      choices.sort((a, b) => b.score - a.score);
      const again = new Map<string, Hypothesis>();
      for (const { score, hyp, y, d } of choices.slice(0, beam)) {
        const h: Hypothesis = { ...hyp, logProb: score, nextFrame: now + d };
        if (y === BLANK) h.trailing += d;
        else {
          h.tokens = [...hyp.tokens, y];
          h.trailing = Math.max(0, d - 1);
          h.frames = [...hyp.frames, now];
          if (graph !== null) {
            const [bonus, to] = graph.step(hyp.state!, y);
            h.logProb += bonus;
            h.state = to;
          }
          if (d === 0 && last) h.nextFrame = now + 1;
        }
        const into = h.nextFrame > now ? waiting : again;
        const key = h.tokens.join(",");
        const old = into.get(key);
        // the same text reached two ways: add the probabilities, keep the likelier timing
        into.set(key, old === undefined ? h : { ...(h.logProb > old.logProb ? h : old), logProb: logAddExp(old.logProb, h.logProb) });
      }
      const ranked = [...waiting.entries(), ...again.entries()].sort((a, b) => b[1].logProb - a[1].logProb).slice(0, beam);
      waiting = new Map(ranked.filter(([, h]) => h.nextFrame > now));
      active = new Map(ranked.filter(([, h]) => h.nextFrame <= now));
    }
    s.hyps = waiting;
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
