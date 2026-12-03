/**
 * Getting samples out of audio files.
 *
 * WAV files are read by the small parser below, so they keep their own sample rate (the
 * recogniser resamples them itself, exactly as the Python package does) and work in Node
 * and in Web Workers. Everything else (mp3, ogg, flac, m4a, webm...) is decoded with the
 * Web Audio API, which only exists on the main thread of a browser.
 */
import { SAMPLE_RATE } from "./model/features.js";

export interface DecodedAudio {
  /** Mono samples in [-1, 1]. */
  samples: Float32Array;
  sampleRate: number;
}

export type Samples =
  | Float32Array | Float64Array | Int8Array | Int16Array | Int32Array | Uint8Array | Uint16Array | Uint32Array
  | readonly number[];

/** Samples of one channel, or a list of channels (as an AudioBuffer has them). */
export type AudioInput = Samples | readonly Samples[];

const INT_SCALE: [new (n: number) => ArrayLike<number>, number][] = [
  [Int16Array, 32768], [Int32Array, 2147483648], [Int8Array, 128], [Uint8Array, 256], [Uint16Array, 65536], [Uint32Array, 4294967296],
];

function toFloat32(a: Samples): Float32Array {
  if (a instanceof Float32Array) return a;
  for (const [type, scale] of INT_SCALE) {
    if (a instanceof type) {                         // integer PCM -> [-1, 1]
      const out = new Float32Array(a.length);
      for (let i = 0; i < a.length; i++) out[i] = a[i]! / scale;
      return out;
    }
  }
  return Float32Array.from(a as ArrayLike<number>);
}

/** Float in [-1, 1] or integer PCM, one channel or a list of channels -> mono float32. */
export function toMonoFloat32(samples: AudioInput): Float32Array {
  const first = (samples as ArrayLike<unknown>)[0];
  const planar = Array.isArray(samples) && samples.length > 0 && typeof first !== "number";
  if (!planar) {
    if (!ArrayBuffer.isView(samples) && !Array.isArray(samples)) {
      throw new Error("Expected an array of samples or a list of channels");
    }
    return toFloat32(samples as Samples);
  }
  const channels = (samples as readonly Samples[]).map(toFloat32);
  const n = channels[0]!.length;
  if (channels.some((c) => c.length !== n)) throw new Error("All channels must have the same length");
  if (channels.length === 1) return channels[0]!;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (const c of channels) sum += c[i]!;
    out[i] = sum / channels.length;
  }
  return out;
}

/**
 * Reads a WAV file (PCM 8/16/24/32-bit or float 32/64-bit). Returns null if the bytes are
 * not a WAV file or use a codec this reader does not know.
 */
export function parseWav(bytes: ArrayBuffer | Uint8Array): { sampleRate: number; channels: Float32Array[] } | null {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const tag = (at: number): string => String.fromCharCode(buf[at]!, buf[at + 1]!, buf[at + 2]!, buf[at + 3]!);
  if (buf.length < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;
  let format = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bits = 0;
  let blockAlign = 0;
  let pos = 12;
  while (pos + 8 <= buf.length) {
    const id = tag(pos);
    const size = view.getUint32(pos + 4, true);
    const body = pos + 8;
    if (id === "fmt " && size >= 16) {
      format = view.getUint16(body, true);
      numChannels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      blockAlign = view.getUint16(body + 12, true);
      bits = view.getUint16(body + 14, true);
      if (format === 0xfffe && size >= 26) format = view.getUint16(body + 24, true);     // WAVE_FORMAT_EXTENSIBLE
    } else if (id === "data") {
      if (!numChannels || !sampleRate || !blockAlign) return null;
      const float = format === 3;
      if (!(format === 1 && [8, 16, 24, 32].includes(bits)) && !(float && (bits === 32 || bits === 64))) return null;
      // a streamed file may carry a wrong (0 or 0xFFFFFFFF) length: use what is there
      const n = Math.floor(Math.min(size, buf.length - body) / blockAlign);
      const step = bits / 8;
      const channels = Array.from({ length: numChannels }, () => new Float32Array(n));
      for (let i = 0; i < n; i++) {
        for (let c = 0; c < numChannels; c++) {
          const at = body + i * blockAlign + c * step;
          let v: number;
          if (float) v = bits === 32 ? view.getFloat32(at, true) : view.getFloat64(at, true);
          else if (bits === 8) v = (buf[at]! - 128) / 128;
          else if (bits === 16) v = view.getInt16(at, true) / 32768;
          else if (bits === 24) v = ((view.getInt8(at + 2) << 16) | (buf[at + 1]! << 8) | buf[at]!) / 8388608;
          else v = view.getInt32(at, true) / 2147483648;
          channels[c]![i] = v;
        }
      }
      return { sampleRate, channels };
    }
    pos = body + size + (size & 1);
  }
  return null;
}

interface WebAudioGlobals {
  OfflineAudioContext?: typeof OfflineAudioContext;
  webkitOfflineAudioContext?: typeof OfflineAudioContext;
}

async function decodeWithWebAudio(bytes: ArrayBuffer, sampleRate: number): Promise<DecodedAudio> {
  const g = globalThis as unknown as WebAudioGlobals;
  const Ctx = g.OfflineAudioContext ?? g.webkitOfflineAudioContext;
  if (!Ctx) {
    throw new Error(
      "This audio format needs the Web Audio API, which is not available here (Node or a Web Worker). " +
        "Decode the file on the page and pass the samples, or use a WAV file.",
    );
  }
  let ctx: OfflineAudioContext;
  try {
    ctx = new Ctx(1, 1, sampleRate);            // decodeAudioData resamples to the context's rate
  } catch {
    ctx = new Ctx(1, 1, 44100);                 // a browser that does not allow this rate
  }
  const buffer = await new Promise<AudioBuffer>((resolve, reject) => {
    const p = ctx.decodeAudioData(bytes, resolve, reject);    // callbacks for old Safari, promise elsewhere
    if (p && typeof p.then === "function") p.then(resolve, reject);
  });
  const channels: Float32Array[] = [];
  for (let c = 0; c < buffer.numberOfChannels; c++) channels.push(buffer.getChannelData(c));
  return { samples: toMonoFloat32(channels), sampleRate: buffer.sampleRate };
}

/**
 * Decodes an audio file to mono float32. WAV keeps its own sample rate; other formats are
 * decoded by the browser, which also resamples them to `sampleRate` (16 kHz by default).
 */
export async function decodeAudio(
  input: Blob | ArrayBuffer | ArrayBufferView,
  options: { sampleRate?: number } = {},
): Promise<DecodedAudio> {
  let bytes: ArrayBuffer;
  if (input instanceof ArrayBuffer) bytes = input;
  else if (ArrayBuffer.isView(input)) {
    bytes = input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength) as ArrayBuffer;
  } else bytes = await input.arrayBuffer();
  const wav = parseWav(bytes);
  if (wav) return { samples: toMonoFloat32(wav.channels), sampleRate: wav.sampleRate };
  // decodeAudioData takes ownership of the buffer it is given: hand it a copy
  return decodeWithWebAudio(bytes.slice(0), options.sampleRate ?? SAMPLE_RATE);
}
