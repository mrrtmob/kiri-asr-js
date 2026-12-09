/**
 * Split Khmer text into words. Khmer is written without spaces between words.
 *
 * How it works
 *   1. The text is cut into clusters: a consonant with everything attached to it (subscript
 *      consonants, vowels, signs). A word never ends inside a cluster.
 *   2. For every cluster the model scores "a new word starts here" against "the word goes
 *      on", from the cluster itself and the three clusters on each side of it.
 *   3. The best sequence of decisions for the whole text is taken (Viterbi search).
 *
 * The model is a linear-chain CRF. Its weights (khmer_words.json.gz, 1.4 MB, fetched the first
 * time words are asked for) and the features in this file come from khmer-nltk
 * (https://github.com/VietHoang1512/khmer-nltk, Apache License 2.0) by Phan Viet Hoang, whose
 * approach follows Phylypo Tum's Khmer word segmentation with CRF. Same code and same numbers
 * as kiri_asr/khmer_words.py in the Python package. See NOTICE.
 */

const CONSONANTS = new Set("កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវឝឞសហឡអឣឤឥឦឧឨឩឪឫឬឭឮឯឰឱឲឳ");   // and independent vowels
const VOWELS = new Set("឴឵ាិីឹឺុូួើឿៀេែៃោៅំះៈ");
const SUBSCRIPT = "្";
const DIACRITICS = new Set("៉៊់៌៍៎៏័");
const SYMBOLS = new Set("៕។៛ៗ៚៙៘,.? ");
const NUMBERS = new Set("០១២៣៤៥៦៧៨៩0123456789");
const LATIN = new Set("abcdefghijklmnopqrstuvwxyz0123456789");

/** The numbers of the word model. */
export interface KhmerWordModel {
  /** Feature name -> how much it favours "a new word starts here". */
  weights: Map<string, number>;
  /** Scores for: goes on -> goes on, goes on -> start, start -> goes on, start -> start. */
  transitions: [number, number, number, number];
}

/** Splits Khmer text into words. */
export type WordSplitter = (text: string) => string[];

/** Where the model data comes from: a URL, or the bytes of khmer_words.json(.gz). */
export type KhmerWordsSource = string | URL | Uint8Array | ArrayBuffer;

const isLunar = (ch: string): boolean => ch >= "᧠" && ch <= "᧿";
const isKhmer = (ch: string): boolean => (ch >= "ក" && ch <= "៿") || SYMBOLS.has(ch) || isLunar(ch);
const startsCluster = (ch: string): boolean =>
  !isKhmer(ch) || CONSONANTS.has(ch) || SYMBOLS.has(ch) || NUMBERS.has(ch) || isLunar(ch);

/** Cut text without spaces into clusters. Runs of digits, and runs of other scripts, stay whole. */
export function clusters(text: string): string[] {
  const chars = Array.from(text);
  const out: string[] = [];
  let cur = "";
  for (let i = 0; i < chars.length; i++) {
    const c = chars[i]!;
    const next = chars[i + 1] ?? "";
    cur += c;
    if (!isKhmer(c) && next !== "" && next !== " " && !isKhmer(next)) continue;
    if (NUMBERS.has(c) && NUMBERS.has(next)) continue;
    if (!isKhmer(c) || next === "" || next === " " || (startsCluster(next) && c !== SUBSCRIPT)) {
      out.push(cur);
      cur = "";
    }
  }
  return out;
}

function charType(ch: string): string {
  if (LATIN.has(ch.toLowerCase())) return "NS";
  if (CONSONANTS.has(ch)) return "C";
  if (VOWELS.has(ch)) return "W";
  if (NUMBERS.has(ch)) return "NS";
  if (ch === SUBSCRIPT) return "S";
  if (DIACRITICS.has(ch)) return "D";
  return "NS";
}

function typeOf(cluster: string): string {
  const n = Array.from(cluster).length;
  return n === 1 ? charType(cluster) : "K" + n;
}

const noSpace = (cluster: string): boolean => charType(Array.from(cluster)[0]!) === "NS";

/** The names of everything the model looks at for cluster i. */
function features(k: string[], i: number): string[] {
  const n = k.length;
  const f = ["kcc:" + k[i], "t:" + typeOf(k[i]!)];
  if (noSpace(k[i]!)) f.push("ns");
  if (i >= 1) {
    f.push("kcc[-1]:" + k[i - 1], "kcc[-1]t:" + typeOf(k[i - 1]!), "kcc[-1:0]:" + k[i - 1] + k[i]);
    if (noSpace(k[i - 1]!)) f.push("ns-1");
  } else f.push("BOS");
  if (i >= 2) {
    f.push("kcc[-2]:" + k[i - 2], "kcc[-2]t:" + typeOf(k[i - 2]!), "kcc[-2:-1]:" + k[i - 2] + k[i - 1],
      "kcc[-2:0]:" + k[i - 2] + k[i - 1] + k[i]);
  }
  if (i >= 3) {
    f.push("kcc[-3]:" + k[i - 3], "kcc[-3]t:" + typeOf(k[i - 3]!),
      "kcc[-3:0]:" + k[i - 3] + k[i - 2] + k[i - 1] + k[i],
      "kcc[-3:-1]:" + k[i - 3] + k[i - 2] + k[i - 1], "kcc[-3:-2]:" + k[i - 3] + k[i - 2]);
  }
  if (i < n - 1) {
    f.push("kcc[+1]:" + k[i + 1], "kcc[+1]t:" + typeOf(k[i + 1]!), "kcc[+1:0]:" + k[i] + k[i + 1]);
    if (noSpace(k[i + 1]!)) f.push("ns+1");
  } else f.push("EOS");
  if (i < n - 2) {
    f.push("kcc[+2]:" + k[i + 2], "kcc[+2]t:" + typeOf(k[i + 2]!), "kcc[+1:+2]:" + k[i + 1] + k[i + 2],
      "kcc[0:+2]:" + k[i] + k[i + 1] + k[i + 2]);
    if (noSpace(k[i + 2]!)) f.push("ns+2");
  }
  if (i < n - 3) {
    f.push("kcc[+3]:" + k[i + 3], "kcc[+3]t:" + typeOf(k[i + 3]!), "kcc[+2:+3]:" + k[i + 2] + k[i + 3],
      "kcc[+1:+3]:" + k[i + 1] + k[i + 2] + k[i + 3],
      "kcc[0:+3]:" + k[i] + k[i + 1] + k[i + 2] + k[i + 3]);
  }
  return f;
}

function splitRun(text: string, model: KhmerWordModel): string[] {
  const k = clusters(text);
  if (k.length < 2) return k;
  const [goGo, goStart, startGo, startStart] = model.transitions;
  // how much each cluster favours "a new word starts here" over "the word goes on"
  const favour = k.map((_, i) => {
    let sum = 0;
    for (const name of features(k, i)) sum += model.weights.get(name) ?? 0;
    return sum;
  });
  // Viterbi: best score of a path that ends in "goes on" (go) or in "starts" (start)
  let go = 0;
  let start = favour[0]!;
  const back: [boolean, boolean][] = [];      // for each cluster: was the one before a start, per ending
  for (let i = 1; i < k.length; i++) {
    const a = go + goGo, b = start + startGo, c = go + goStart, d = start + startStart;
    back.push([b > a, d > c]);
    go = Math.max(a, b);
    start = Math.max(c, d) + favour[i]!;
  }
  let isStart = start > go;
  const starts: boolean[] = new Array<boolean>(k.length).fill(false);
  for (let i = k.length - 1; i > 0; i--) {
    starts[i] = isStart;
    isStart = back[i - 1]![isStart ? 1 : 0];
  }
  const words = [k[0]!];
  for (let i = 1; i < k.length; i++) {
    if (starts[i]) words.push(k[i]!);
    else words[words.length - 1] += k[i]!;
  }
  return words;
}

/** Khmer text -> its words, with a loaded model. Joined, the words give the text back (spaces are dropped). */
export function splitWordsWith(model: KhmerWordModel, text: string): string[] {
  const words: string[] = [];
  for (const run of text.replace(/​/g, " ").split(/\s+/)) if (run) words.push(...splitRun(run, model));
  return words;
}

async function gunzip(bytes: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([bytes as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function read(source: KhmerWordsSource): Promise<Uint8Array> {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  const url = new URL(String(source), typeof location !== "undefined" ? location.href : undefined);
  if (url.protocol === "file:") {
    // Node: fetch() does not read files. The name is in a variable so bundlers leave it alone.
    const fs = "node:fs/promises";
    const { readFile } = (await import(/* @vite-ignore */ fs)) as { readFile(path: URL): Promise<Uint8Array> };
    return new Uint8Array(await readFile(url));
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not download the Khmer word model (${r.status} ${r.statusText}): ${url.href}`);
  return new Uint8Array(await r.arrayBuffer());
}

/** Read the model from the bytes of khmer_words.json or khmer_words.json.gz. */
export async function parseKhmerWords(bytes: Uint8Array): Promise<KhmerWordModel> {
  // a server may already have unpacked the file on the way; gzip data starts with 1f 8b
  const raw = bytes[0] === 0x1f && bytes[1] === 0x8b ? await gunzip(bytes) : bytes;
  const data = JSON.parse(new TextDecoder().decode(raw)) as { weights: Record<string, number>; transitions: [number, number, number, number] };
  return { weights: new Map(Object.entries(data.weights)), transitions: data.transitions };
}

/** The file that ships with this package, next to the script. */
export const DEFAULT_KHMER_WORDS_URL = /* @__PURE__ */ (() => new URL("./khmer_words.json.gz", import.meta.url))();

const loaded = new Map<string, Promise<WordSplitter>>();

/**
 * The Khmer word splitter: downloads its model (once per URL) and resolves to a function
 * from text to words.
 *
 *     const split = await loadKhmerWords();
 *     split("សួស្តីខ្ញុំឈ្មោះគីរី");   // ["សួស្តី", "ខ្ញុំ", "ឈ្មោះ", "គីរី"]
 */
export function loadKhmerWords(source: KhmerWordsSource = DEFAULT_KHMER_WORDS_URL): Promise<WordSplitter> {
  const make = async (): Promise<WordSplitter> => {
    const model = await parseKhmerWords(await read(source));
    return (text: string) => splitWordsWith(model, text);
  };
  if (source instanceof Uint8Array || source instanceof ArrayBuffer) return make();
  const key = String(source);
  let p = loaded.get(key);
  if (!p) {
    p = make();
    loaded.set(key, p);
    p.catch(() => loaded.delete(key));       // a failed download can be tried again
  }
  return p;
}
