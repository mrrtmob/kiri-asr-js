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
export declare const MAX_TOKEN_SECONDS = 0.2;
/** Words with times from the tokens of one segment that spans `start`..`end` seconds. */
export declare function buildWords(tokens: readonly Token[], start: number, end: number, splitter?: WordSplitter | null): Word[];
//# sourceMappingURL=words.d.ts.map