import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { KiriASR, parseWav, type KiriASROptions } from "../src/index.js";

export const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), "fixtures");

/** The model the Python reference in fixtures/reference.json was made with. */
export const MODEL_DIR = process.env["KIRI_ASR_MODEL_DIR"] ?? "/Users/tmob/Desktop/ASR/models/kiri-asr-v4-epoch43-avg3";
export const HAS_MODEL = existsSync(join(MODEL_DIR, "encoder.onnx"));
if (!HAS_MODEL) console.warn(`Model folder not found (${MODEL_DIR}): the tests that need it are skipped. Set KIRI_ASR_MODEL_DIR.`);

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const reference: any = JSON.parse(readFileSync(join(FIXTURES, "reference.json"), "utf-8"));

export function readWav(name: string): { samples: Float32Array; sampleRate: number } {
  const wav = parseWav(new Uint8Array(readFileSync(join(FIXTURES, "wav", name))));
  if (!wav) throw new Error(`cannot read ${name}`);
  return { samples: wav.channels[0]!, sampleRate: wav.sampleRate };
}

export function readInt16(name: string): Int16Array {
  const bytes = readFileSync(join(FIXTURES, "wav", name));
  // the fixtures are written by Python's wave module: a 44-byte header, then the samples
  return new Int16Array(bytes.buffer.slice(bytes.byteOffset + 44, bytes.byteOffset + bytes.length));
}

export function readF32(name: string): Float32Array {
  const bytes = readFileSync(join(FIXTURES, name));
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
}

export const modelFile = (name: string): Uint8Array => new Uint8Array(readFileSync(join(MODEL_DIR, name)));

/** A recogniser for one of the settings in reference.json (Python keyword arguments). */
export function loadAsr(setting: string, extra: Partial<KiriASROptions> = {}): Promise<KiriASR> {
  const s = reference.settings[setting] as { precision: "fp32" | "int8"; decoding_method: KiriASROptions["decodingMethod"]; blank_penalty: number };
  const ext = s.precision === "int8" ? ".int8.onnx" : ".onnx";
  return KiriASR.load({
    model: {
      encoder: modelFile(`encoder${ext}`), decoder: modelFile(`decoder${ext}`), joiner: modelFile(`joiner${ext}`),
      tokens: modelFile("tokens.txt"), bpeModel: modelFile("bpe.model"),
    },
    precision: s.precision, decodingMethod: s.decoding_method!, blankPenalty: s.blank_penalty, ...extra,
  });
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
  return m;
}
