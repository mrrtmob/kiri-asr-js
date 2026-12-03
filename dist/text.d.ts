/**
 * Khmer text normalisation and character error rate.
 *
 * This is the same normalisation the model was trained with, so use it on
 * reference text before comparing with model output.
 */
/** Python's str.strip(). */
export declare function strip(text: string): string;
/** Python's str.split() with no argument: split on runs of white space, no empty parts. */
export declare function splitWords(text: string): string[];
/**
 * NFC -> drop zero-width chars -> punctuation/symbols to space ->
 * lower-case (only affects Latin) -> collapse whitespace.
 */
export declare function normalizeText(text: string | null | undefined): string;
/** Character error rate in percent, after normalisation, spaces ignored. */
export declare function cer(reference: string, hypothesis: string): number;
//# sourceMappingURL=text.d.ts.map