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
/** Cut text without spaces into clusters. Runs of digits, and runs of other scripts, stay whole. */
export declare function clusters(text: string): string[];
/** Khmer text -> its words, with a loaded model. Joined, the words give the text back (spaces are dropped). */
export declare function splitWordsWith(model: KhmerWordModel, text: string): string[];
/** Read the model from the bytes of khmer_words.json or khmer_words.json.gz. */
export declare function parseKhmerWords(bytes: Uint8Array): Promise<KhmerWordModel>;
/** The file that ships with this package, next to the script. */
export declare const DEFAULT_KHMER_WORDS_URL: URL;
/**
 * The Khmer word splitter: downloads its model (once per URL) and resolves to a function
 * from text to words.
 *
 *     const split = await loadKhmerWords();
 *     split("សួស្តីខ្ញុំឈ្មោះគីរី");   // ["សួស្តី", "ខ្ញុំ", "ឈ្មោះ", "គីរី"]
 */
export declare function loadKhmerWords(source?: KhmerWordsSource): Promise<WordSplitter>;
//# sourceMappingURL=khmer-words.d.ts.map