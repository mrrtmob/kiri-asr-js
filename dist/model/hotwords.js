/**
 * Hotwords: make the recogniser lean towards words and phrases you list.
 *
 * Tokenizer      splits a hotword into the model's own tokens. It reads the token list and
 *                their scores straight from the model's `bpe.model` file and picks the
 *                best-scoring split, which is what the training tokeniser does.
 * ContextGraph   a trie of all hotwords with fall-back links (Aho-Corasick), so every
 *                hypothesis is matched against every hotword in one step per token.
 *
 * How the bonus works: a hotword matched to its end earns its full bonus, once, whatever its
 * length. On the way there each token earns a small advance, so the hypothesis is not dropped
 * before the word is complete; the advance is always taken back when the match ends or breaks.
 */
import { eachField, readString } from "./protobuf.js";
import { splitWords, strip } from "../text.js";
/** How the tokeniser writes a word boundary. */
export const SPACE = "▁";
/** [piece, score] for every token, in id order, from the bytes of a sentencepiece model file. */
export function readPieces(bytes) {
    const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const pieces = [];
    eachField(buf, 0, buf.length, (f) => {
        if (f.num !== 1 || f.wire !== 2)
            return; // repeated SentencePiece pieces = 1
        let piece = "";
        let score = 0.0;
        eachField(buf, f.start, f.end, (p) => {
            if (p.num === 1 && p.wire === 2)
                piece = readString(buf, p.start, p.end);
            else if (p.num === 2 && p.wire === 5)
                score = view.getFloat32(p.start, true);
        });
        pieces.push([piece, score]);
    });
    if (pieces.length === 0)
        throw new Error("the file does not look like a sentencepiece model");
    return pieces;
}
// ---- text -> token ids -----------------------------------------------------------------
export class Tokenizer {
    ids = new Map();
    score = new Map();
    /** Length of the longest token, in characters. */
    maxLen;
    /**
     * pieces: token strings in id order. scores: their log-probabilities; without them the
     * split with the fewest tokens is used. The first `reserved` ids are control tokens.
     */
    constructor(pieces, scores, reserved = 3) {
        let maxLen = 0;
        pieces.forEach((p, i) => {
            if (i < reserved || !p)
                return;
            this.ids.set(p, i);
            this.score.set(p, scores ? scores[i] : -1.0);
        });
        for (const p of this.ids.keys())
            maxLen = Math.max(maxLen, Array.from(p).length);
        this.maxLen = this.ids.size ? maxLen : 1;
    }
    /** From the token list (tokens.txt, in id order) and, if there is one, the bytes of bpe.model. */
    static fromFiles(tokens, bpeModel) {
        if (bpeModel) {
            const pairs = readPieces(bpeModel);
            return new Tokenizer(pairs.map((p) => p[0]), pairs.map((p) => p[1]));
        }
        return new Tokenizer(tokens);
    }
    /**
     * Token ids of `text`, or null if it has a character the model has no token for.
     * wordStart=false gives the split used when the text follows another word with no space.
     */
    encode(text, wordStart = true) {
        let joined = splitWords(text.normalize("NFKC")).join(SPACE);
        if (!joined)
            return null;
        if (wordStart)
            joined = SPACE + joined;
        const cps = Array.from(joined);
        const n = cps.length;
        const best = new Float64Array(n + 1).fill(-Infinity);
        const back = new Int32Array(n + 1);
        best[0] = 0.0;
        for (let end = 1; end <= n; end++) {
            for (let start = Math.max(0, end - this.maxLen); start < end; start++) {
                const s = this.score.get(cps.slice(start, end).join(""));
                if (s !== undefined && best[start] + s > best[end]) {
                    best[end] = best[start] + s;
                    back[end] = start;
                }
            }
        }
        if (best[n] === -Infinity)
            return null;
        const out = [];
        for (let end = n; end > 0; end = back[end])
            out.push(this.ids.get(cps.slice(back[end], end).join("")));
        return out.reverse();
    }
}
// ---- matching hotwords while decoding ----------------------------------------------------
export class ContextNode {
    next = new Map();
    fail;
    /** Advance for the token that leads here. */
    bonus = 0.0;
    /** Advances from the root to here: taken back when the match ends or breaks. */
    total = 0.0;
    isEnd = false;
    /** Full bonus of the hotword that ends here. */
    final = 0.0;
    /** Kept for good on arriving here (a hotword, or one ending here, is complete). */
    reward = 0.0;
}
export class ContextGraph {
    root;
    numPhrases = 0;
    /**
     * phrases: [token ids, bonus for the whole phrase] for every hotword variant.
     * advance: share of the bonus lent out token by token while a match is in progress.
     */
    constructor(phrases, advance = 0.5) {
        const root = (this.root = new ContextNode());
        root.fail = root;
        for (const [tokens, score] of phrases) {
            if (tokens.length === 0)
                continue;
            this.numPhrases += 1;
            let node = root;
            const perToken = (advance * score) / tokens.length;
            for (const t of tokens) {
                let nxt = node.next.get(t);
                if (nxt === undefined) {
                    nxt = new ContextNode();
                    node.next.set(t, nxt);
                }
                nxt.bonus = Math.max(nxt.bonus, perToken);
                nxt.total = node.total + nxt.bonus;
                node = nxt;
            }
            node.isEnd = true;
            node.final = Math.max(node.final, score);
        }
        const queue = [];
        for (const child of root.next.values()) {
            child.fail = root;
            queue.push(child);
        }
        for (let head = 0; head < queue.length; head++) { // breadth first: parents before children
            const node = queue[head];
            let ended = node.isEnd ? node : null;
            let f = node.fail;
            while (ended === null && f !== root) {
                if (f.isEnd)
                    ended = f;
                f = f.fail;
            }
            node.reward = ended !== null ? ended.final : 0.0;
            for (const [t, child] of node.next) {
                f = node.fail;
                while (!f.next.has(t) && f !== root)
                    f = f.fail;
                const target = f.next.get(t);
                child.fail = target !== undefined && target !== child ? target : root;
                queue.push(child);
            }
        }
    }
    /** [bonus for adding `token` to a hypothesis in `state`, its new state]. */
    step(state, token) {
        const nxt = state.next.get(token);
        if (nxt !== undefined)
            return [nxt.bonus + nxt.reward, nxt];
        let node = state.fail;
        while (!node.next.has(token) && node !== this.root)
            node = node.fail;
        node = node.next.get(token) ?? this.root;
        return [node.total - state.total + node.reward, node];
    }
    /** Bonus a hypothesis is holding for a hotword it has not finished. */
    static pending(state) {
        return state.total;
    }
}
// what Python's float() accepts
const FLOAT = /^[+-]?(?:(?:\d+(?:_\d+)*\.?(?:\d+(?:_\d+)*)?|\.\d+(?:_\d+)*)(?:[eE][+-]?\d+(?:_\d+)*)?|inf(?:inity)?|nan)$/i;
function parseFloatStrict(text) {
    const t = strip(text);
    if (!FLOAT.test(t))
        return null;
    const lower = t.toLowerCase().replace(/_/g, "");
    if (lower.endsWith("nan"))
        return NaN;
    if (lower.includes("inf"))
        return lower.startsWith("-") ? -Infinity : Infinity;
    return Number(lower);
}
/** One hotword or phrase per line. Optional own strength: `phrase :2.5`. '#' starts a comment. */
export function parseHotwords(lines, defaultScore) {
    const out = [];
    for (const raw of lines) {
        const hash = raw.indexOf("#");
        let line = strip(hash < 0 ? raw : raw.slice(0, hash));
        if (!line)
            continue;
        let score = defaultScore;
        const at = line.lastIndexOf(" :");
        if (at >= 0) {
            const value = parseFloatStrict(line.slice(at + 2));
            if (value !== null) {
                score = value;
                line = strip(line.slice(0, at));
            }
        }
        if (line)
            out.push([line, score]);
    }
    return out;
}
/**
 * Returns the graph and the hotwords that were skipped. Each hotword is added as it appears
 * at the start of a word and as it appears glued to the previous word, because Khmer is
 * often written without spaces.
 */
export function buildGraph(hotwords, tokenizer, normalize, advance = 0.5) {
    const phrases = [];
    const skipped = [];
    for (const [text, score] of hotwords) {
        const clean = normalize ? normalize(text) : text;
        const variants = new Map();
        for (const v of [tokenizer.encode(clean, true), tokenizer.encode(clean, false)]) {
            if (v && v.length)
                variants.set(v.join(","), v);
        }
        if (variants.size === 0) {
            skipped.push(text);
            continue;
        }
        for (const v of variants.values())
            phrases.push([v, score]);
    }
    return { graph: new ContextGraph(phrases, advance), skipped };
}
//# sourceMappingURL=hotwords.js.map