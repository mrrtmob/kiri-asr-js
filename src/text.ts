/**
 * Khmer text normalisation and character error rate.
 *
 * This is the same normalisation the model was trained with, so use it on
 * reference text before comparing with model output.
 */

// What Python's str.isspace() / str.split() / str.strip() treat as white space. JavaScript's
// \s differs slightly (it has U+FEFF and lacks U+001C..U+001F and U+0085).
const WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const WS_RUN = new RegExp(`[${WS}]+`, "g");
const WS_EDGES = new RegExp(`^[${WS}]+|[${WS}]+$`, "g");
const WS_CHAR = new RegExp(`^[${WS}]$`);

/** Python's str.strip(). */
export function strip(text: string): string {
  return text.replace(WS_EDGES, "");
}

/** Python's str.split() with no argument: split on runs of white space, no empty parts. */
export function splitWords(text: string): string[] {
  const t = strip(text);
  return t ? t.split(WS_RUN) : [];
}

// Zero-width / invisible format characters. U+200B is very common in Khmer text.
const ZERO_WIDTH = /[​‌‍‎‏⁠﻿­]/g;
// P* = punctuation (includes Khmer ។ ៕ ៖), S* = symbols. The spoken repetition sign
// U+17D7 is a letter (Lm) and is therefore kept.
const PUNCT_OR_SYMBOL = /[\p{P}\p{S}]/gu;
const OTHER = /\p{C}/gu;

/**
 * NFC -> drop zero-width chars -> punctuation/symbols to space ->
 * lower-case (only affects Latin) -> collapse whitespace.
 */
export function normalizeText(text: string | null | undefined): string {
  if (text === null || text === undefined) return "";
  let t = text.normalize("NFC");
  t = t.replace(ZERO_WIDTH, "");
  t = t.replace(PUNCT_OR_SYMBOL, " ");
  t = t.replace(OTHER, (c) => (WS_CHAR.test(c) ? c : ""));
  t = t.toLowerCase();
  return strip(t.replace(WS_RUN, " "));
}

function chars(text: string): string[] {
  return Array.from(normalizeText(text)).filter((c) => !WS_CHAR.test(c));
}

function editDistance(a: string[], b: string[]): number {
  let ref = a;
  let hyp = b;
  if (ref.length < hyp.length) [ref, hyp] = [hyp, ref];
  let prev = Array.from({ length: hyp.length + 1 }, (_, i) => i);
  for (let i = 1; i <= ref.length; i++) {
    const cur = [i];
    for (let j = 1; j <= hyp.length; j++) {
      cur.push(Math.min(prev[j]! + 1, cur[j - 1]! + 1, prev[j - 1]! + (ref[i - 1] !== hyp[j - 1] ? 1 : 0)));
    }
    prev = cur;
  }
  return prev[prev.length - 1]!;
}

/** Character error rate in percent, after normalisation, spaces ignored. */
export function cer(reference: string, hypothesis: string): number {
  const ref = chars(reference);
  const hyp = chars(hypothesis);
  if (ref.length === 0) throw new Error("CER is undefined for an empty reference");
  return (100.0 * editDistance(ref, hyp)) / ref.length;
}
