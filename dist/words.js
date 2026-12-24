/**
 * After a pause, a word is taken to begin this long before its first token is written. Measured on
 * 60 FLEURS Khmer clips with kiri-asr-medium: the first token came a median 0.19 s after speech began.
 */
export const MAX_TOKEN_SECONDS = 0.2;
const FRAME_SECONDS = 0.04;
const isKhmer = (ch) => (ch >= "ក" && ch <= "៿") || (ch >= "᧠" && ch <= "᧿");
const isPunct = (ch) => /[\p{P}\p{S}]/u.test(ch);
const isSpace = (ch) => /\s/u.test(ch);
const isCjk = (ch) => /[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]/u.test(ch);
const round2 = (x) => Math.round(x * 100) / 100;
/** The text of the tokens, and for each character the time it begins and ends. A token's characters share its span evenly. */
function charTimes(tokens, start, end) {
    const chars = [];
    const begins = [];
    const ends = [];
    let prev = start; // when the previous token was written
    for (const [piece, time] of tokens) {
        const t = Math.min(Math.max(time, prev), end);
        let t0 = Math.max(prev, t - MAX_TOKEN_SECONDS);
        if (t0 >= t)
            t0 = Math.max(start, t - FRAME_SECONDS); // two tokens on one frame, or a time past the end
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
function spans(chars) {
    const out = [];
    let a = -1;
    let kind = null;
    for (let i = 0; i <= chars.length; i++) {
        const c = i < chars.length ? chars[i] : " ";
        if (isSpace(c)) {
            if (a >= 0)
                out.push([a, i, Boolean(kind)]);
            a = -1;
            kind = null;
            continue;
        }
        const k = isPunct(c) ? null : isKhmer(c);
        if (a < 0) {
            a = i;
            kind = k;
        }
        else if (k !== null && kind !== null && k !== kind) {
            out.push([a, i, kind]);
            a = i;
            kind = k;
        }
        else if (kind === null)
            kind = k;
    }
    return out;
}
/** Split a stretch of Khmer into words. The pieces always join back to `text`. */
function splitKhmer(text, splitter) {
    if (splitter === null)
        return [text];
    let parts;
    try {
        parts = (splitter(text) ?? []).filter((p) => p && p.trim() !== "");
    }
    catch {
        return [text];
    }
    if (parts.join("") !== text)
        return [text]; // a splitter that changes the text cannot be mapped back
    const words = [];
    let lead = "";
    for (const p of parts) {
        if (Array.from(p).every(isPunct)) { // punctuation goes with the word before it
            if (words.length)
                words[words.length - 1] += p;
            else
                lead += p;
        }
        else {
            words.push(lead + p);
            lead = "";
        }
    }
    if (lead)
        words.push(lead);
    return words;
}
/** Each Chinese or Japanese character on its own, other letters and digits kept together. */
function splitCjk(text) {
    const parts = [];
    let last = { cjk: false, punct: true }; // what the last part holds
    for (const c of text) {
        const cjk = isCjk(c);
        const punct = isPunct(c);
        if (parts.length && (punct || last.punct || !(cjk || last.cjk))) {
            parts[parts.length - 1] += c;
            last = { cjk: last.cjk || cjk, punct: last.punct && punct };
        }
        else {
            parts.push(c);
            last = { cjk, punct };
        }
    }
    return parts;
}
/** Words with times from the tokens of one segment that spans `start`..`end` seconds. */
export function buildWords(tokens, start, end, splitter = null) {
    if (tokens.length === 0)
        return [];
    end = Math.max(end, start + FRAME_SECONDS);
    const { chars, begins, ends } = charTimes(tokens, start, end);
    const words = [];
    for (const [a, b, khmer] of spans(chars)) {
        const text = chars.slice(a, b).join("");
        let i = a;
        for (const part of khmer ? splitKhmer(text, splitter) : splitCjk(text)) {
            const j = i + Array.from(part).length;
            words.push({ text: part, start: round2(begins[i]), end: round2(Math.max(ends[j - 1], begins[i] + 0.01)) });
            i = j;
        }
    }
    return words;
}
//# sourceMappingURL=words.js.map