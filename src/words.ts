/**
 * Word-level timestamps.
 *
 * The model writes each token on one 40 ms frame of audio, so every token has a time. A word
 * is built from the tokens that spell it:
 *
 *   - text is split at spaces, and where Khmer script meets Latin letters or digits;
 *   - a stretch of Khmer has no spaces between its words, so it goes through a Khmer word
 *     splitter (khmer-words.ts, or one you pass in). Without one, a stretch of Khmer between
 *     two spaces stays one unit;
 *   - Chinese and Japanese characters are one word each;
 *   - punctuation stays with the word before it.
 *
 * Times are estimates in 40 ms steps. A token is written once the model has heard it, so a
 * token's sound lies between the previous token's time and its own; a word runs from where
 * its first token begins to the time its last token was written. Same rules as
 * kiri_asr/words.py in the Python package.
 */
import type { WordSplitter } from "./khmer-words.js";

/** A piece of text as in tokens.txt, and the second (from the stream start) the model wrote it. */
export type Token = [piece: string, time: number];

/** One word with its place in the audio (seconds from the start of the stream). */
export interface Word {
  text: string;
  start: number;
  end: number;
}

/**
 * After a pause, a word is taken to begin this long before its first token is written. Measured on
 * 60 FLEURS Khmer clips with kiri-asr-medium: the first token came a median 0.19 s after speech began.
 */
export const MAX_TOKEN_SECONDS = 0.2;
const FRAME_SECONDS = 0.04;

const isKhmer = (ch: string): boolean => (ch >= "ក" && ch <= "៿") || (ch >= "᧠" && ch <= "᧿");
const isPunct = (ch: string): boolean => /[\p{P}\p{S}]/u.test(ch);
const isSpace = (ch: string): boolean => /\s/u.test(ch);
const isCjk = (ch: string): boolean => /[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]/u.test(ch);
const round2 = (x: number): number => Math.round(x * 100) / 100;

/** The text of the tokens, and for each character the time it begins and ends. A token's characters share its span evenly. */
function charTimes(tokens: readonly Token[], start: number, end: number): { chars: string[]; begins: number[]; ends: number[] } {
  const chars: string[] = [];
  const begins: number[] = [];
  const ends: number[] = [];
  let prev = start;                                  // when the previous token was written
  for (const [piece, time] of tokens) {
    const t = Math.min(Math.max(time, prev), end);
    let t0 = Math.max(prev, t - MAX_TOKEN_SECONDS);
    if (t0 >= t) t0 = Math.max(start, t - FRAME_SECONDS);   // two tokens on one frame, or a time past the end
    const text = Array.from(piece.replace(/▁/g, " "));
    const n = text.filter((c) => c !== " ").length || 1;
    let i = 0;
    for (const c of text) {
      chars.push(c);
      if (c === " ") {
        begins.push(t0);
        ends.push(t0);
        continue;
      }
      begins.push(t0 + ((t - t0) * i) / n);
      i += 1;
      ends.push(t0 + ((t - t0) * i) / n);
    }
    prev = t;
  }
  return { chars, begins, ends };
}

/** [first, past-last, is Khmer] for every stretch of one script between spaces. Punctuation never starts a new stretch. */
function spans(chars: readonly string[]): [number, number, boolean][] {
  const out: [number, number, boolean][] = [];
  let a = -1;
  let kind: boolean | null = null;
  for (let i = 0; i <= chars.length; i++) {
    const c = i < chars.length ? chars[i]! : " ";
    if (isSpace(c)) {
      if (a >= 0) out.push([a, i, Boolean(kind)]);
      a = -1;
      kind = null;
      continue;
    }
    const k = isPunct(c) ? null : isKhmer(c);
    if (a < 0) {
      a = i;
      kind = k;
    } else if (k !== null && kind !== null && k !== kind) {
      out.push([a, i, kind]);
      a = i;
      kind = k;
    } else if (kind === null) kind = k;
  }
  return out;
}

/** Split a stretch of Khmer into words. The pieces always join back to `text`. */
function splitKhmer(text: string, splitter: WordSplitter | null): string[] {
  if (splitter === null) return [text];
  let parts: string[];
  try {
    parts = (splitter(text) ?? []).filter((p) => p && p.trim() !== "");
  } catch {
    return [text];
  }
  if (parts.join("") !== text) return [text];          // a splitter that changes the text cannot be mapped back
  const words: string[] = [];
  let lead = "";
  for (const p of parts) {
    if (Array.from(p).every(isPunct)) {                // punctuation goes with the word before it
      if (words.length) words[words.length - 1] += p;
      else lead += p;
    } else {
      words.push(lead + p);
      lead = "";
    }
  }
  if (lead) words.push(lead);
  return words;
}

/** Each Chinese or Japanese character on its own, other letters and digits kept together. */
function splitCjk(text: string): string[] {
  const parts: string[] = [];
  let last = { cjk: false, punct: true };              // what the last part holds
  for (const c of text) {
    const cjk = isCjk(c);
    const punct = isPunct(c);
    if (parts.length && (punct || last.punct || !(cjk || last.cjk))) {
      parts[parts.length - 1] += c;
      last = { cjk: last.cjk || cjk, punct: last.punct && punct };
    } else {
      parts.push(c);
      last = { cjk, punct };
    }
  }
  return parts;
}

/** Words with times from the tokens of one segment that spans `start`..`end` seconds. */
export function buildWords(tokens: readonly Token[], start: number, end: number, splitter: WordSplitter | null = null): Word[] {
  if (tokens.length === 0) return [];
  end = Math.max(end, start + FRAME_SECONDS);
  const { chars, begins, ends } = charTimes(tokens, start, end);
  const words: Word[] = [];
  for (const [a, b, khmer] of spans(chars)) {
    const text = chars.slice(a, b).join("");
    let i = a;
    for (const part of khmer ? splitKhmer(text, splitter) : splitCjk(text)) {
      const j = i + Array.from(part).length;
      words.push({ text: part, start: round2(begins[i]!), end: round2(Math.max(ends[j - 1]!, begins[i]! + 0.01)) });
      i = j;
    }
  }
  return words;
}
