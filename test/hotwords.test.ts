import { describe, expect, it } from "vitest";
import { buildGraph, loadTokens, normalizeText, parseHotwords, readPieces, Tokenizer } from "../src/index.js";
import { HAS_MODEL, modelFile, reference } from "./helpers.js";

const hot = reference.hotwords;

describe("hotwords", () => {
  it("parses hotword lines as Python does", () => {
    expect(parseHotwords(hot.parse.lines, hot.parse.default_score)).toEqual(hot.parse.out);
  });
});

describe.skipIf(!HAS_MODEL)("hotwords with the model's token files", () => {
  const tokens = HAS_MODEL ? loadTokens(new TextDecoder().decode(modelFile("tokens.txt"))) : [];
  const bpe = HAS_MODEL ? modelFile("bpe.model") : new Uint8Array();

  it("reads bpe.model: the same pieces as tokens.txt", () => {
    const pieces = readPieces(bpe);
    expect(pieces.map((p) => p[0])).toEqual(tokens);
    expect(pieces.every((p) => Number.isFinite(p[1]))).toBe(true);
  });

  it("splits text into the same token ids as Python", () => {
    const withBpe = Tokenizer.fromFiles(tokens, bpe);
    const without = Tokenizer.fromFiles(tokens, null);
    expect(withBpe.maxLen).toBe(hot.max_len.bpe);
    expect(without.maxLen).toBe(hot.max_len.tokens);
    for (const fx of hot.tokenizer) {
      expect(withBpe.encode(fx.text, true), fx.text).toEqual(fx.bpe_start);
      expect(withBpe.encode(fx.text, false), fx.text).toEqual(fx.bpe_inside);
      expect(without.encode(fx.text, true), fx.text).toEqual(fx.tokens_start);
      expect(without.encode(fx.text, false), fx.text).toEqual(fx.tokens_inside);
    }
  });

  it("walks the context graph with the same bonuses as Python", () => {
    const walk = hot.graph_walk;
    const tokenizer = Tokenizer.fromFiles(tokens, bpe);
    const { graph, skipped } = buildGraph(walk.phrases, tokenizer, normalizeText);
    expect(graph.numPhrases).toBe(walk.num_phrases);
    expect(skipped).toEqual(walk.skipped);
    expect(tokenizer.encode(normalizeText(walk.sentence), true)).toEqual(walk.ids);
    let state = graph.root;
    const bonuses: number[] = [];
    const totals: number[] = [];
    for (const t of walk.ids as number[]) {
      const [bonus, next] = graph.step(state, t);
      bonuses.push(bonus);
      totals.push(next.total);
      state = next;
    }
    expect(bonuses).toEqual(walk.bonuses);
    expect(totals).toEqual(walk.totals);
  });
});
