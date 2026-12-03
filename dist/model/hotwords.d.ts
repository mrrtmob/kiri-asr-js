/** How the tokeniser writes a word boundary. */
export declare const SPACE = "\u2581";
/** [piece, score] for every token, in id order, from the bytes of a sentencepiece model file. */
export declare function readPieces(bytes: Uint8Array | ArrayBuffer): [string, number][];
export declare class Tokenizer {
    private readonly ids;
    private readonly score;
    /** Length of the longest token, in characters. */
    readonly maxLen: number;
    /**
     * pieces: token strings in id order. scores: their log-probabilities; without them the
     * split with the fewest tokens is used. The first `reserved` ids are control tokens.
     */
    constructor(pieces: readonly string[], scores?: readonly number[] | null, reserved?: number);
    /** From the token list (tokens.txt, in id order) and, if there is one, the bytes of bpe.model. */
    static fromFiles(tokens: readonly string[], bpeModel?: Uint8Array | ArrayBuffer | null): Tokenizer;
    /**
     * Token ids of `text`, or null if it has a character the model has no token for.
     * wordStart=false gives the split used when the text follows another word with no space.
     */
    encode(text: string, wordStart?: boolean): number[] | null;
}
export declare class ContextNode {
    next: Map<number, ContextNode>;
    fail: ContextNode;
    /** Advance for the token that leads here. */
    bonus: number;
    /** Advances from the root to here: taken back when the match ends or breaks. */
    total: number;
    isEnd: boolean;
    /** Full bonus of the hotword that ends here. */
    final: number;
    /** Kept for good on arriving here (a hotword, or one ending here, is complete). */
    reward: number;
}
export declare class ContextGraph {
    readonly root: ContextNode;
    numPhrases: number;
    /**
     * phrases: [token ids, bonus for the whole phrase] for every hotword variant.
     * advance: share of the bonus lent out token by token while a match is in progress.
     */
    constructor(phrases: Iterable<readonly [readonly number[], number]>, advance?: number);
    /** [bonus for adding `token` to a hypothesis in `state`, its new state]. */
    step(state: ContextNode, token: number): [number, ContextNode];
    /** Bonus a hypothesis is holding for a hotword it has not finished. */
    static pending(state: ContextNode): number;
}
/** One hotword or phrase per line. Optional own strength: `phrase :2.5`. '#' starts a comment. */
export declare function parseHotwords(lines: Iterable<string>, defaultScore: number): [string, number][];
/**
 * Returns the graph and the hotwords that were skipped. Each hotword is added as it appears
 * at the start of a word and as it appears glued to the previous word, because Khmer is
 * often written without spaces.
 */
export declare function buildGraph(hotwords: Iterable<readonly [string, number]>, tokenizer: Tokenizer, normalize?: ((text: string) => string) | null, advance?: number): {
    graph: ContextGraph;
    skipped: string[];
};
//# sourceMappingURL=hotwords.d.ts.map