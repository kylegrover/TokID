import { describe, it, expect } from "vitest";
import {
  encode,
  decode,
  generate,
  fromUuid,
  toUuid,
  tokenCost,
  WORDS,
  WORDS_4096,
  DENSE_TOKENS,
} from "../src/index.js";

describe("word list integrity", () => {
  it("has exactly 2048 words", () => {
    expect(WORDS.length).toBe(2048);
  });

  it("has no duplicates", () => {
    expect(new Set(WORDS).size).toBe(WORDS.length);
  });

  it("all words are lowercase alpha only", () => {
    for (const w of WORDS) {
      expect(w).toMatch(/^[a-z]+$/);
    }
  });
});

describe("4096 word list integrity", () => {
  it("has exactly 4096 words", () => {
    expect(WORDS_4096.length).toBe(4096);
  });

  it("has no duplicates", () => {
    expect(new Set(WORDS_4096).size).toBe(WORDS_4096.length);
  });

  it("roundtrips 128-bit values in 11 words", () => {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    const encoded = encode(bytes, { mode: "words", wordlist: WORDS_4096 });
    expect(encoded.split(" ").length).toBe(11);
    const decoded = decode(encoded, 16, { mode: "words", wordlist: WORDS_4096 });
    expect(decoded).toEqual(bytes);
  });
});

describe("dense token list integrity", () => {
  it("has exactly 256 tokens", () => {
    expect(DENSE_TOKENS.length).toBe(256);
  });

  it("all tokens are PascalCase 3-letter words", () => {
    for (const t of DENSE_TOKENS) {
      expect(t).toMatch(/^[A-Z][a-z]{2}$/);
    }
  });

  it("has no duplicates", () => {
    expect(new Set(DENSE_TOKENS).size).toBe(DENSE_TOKENS.length);
  });
});

describe("words mode roundtrip", () => {
  it("encodes and decodes 128-bit values", () => {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    const encoded = encode(bytes, { mode: "words" });
    const decoded = decode(encoded, 16, { mode: "words" });
    expect(decoded).toEqual(bytes);
  });

  it("encodes and decodes all zeros", () => {
    const bytes = new Uint8Array(16); // all zeros
    const encoded = encode(bytes, { mode: "words" });
    const decoded = decode(encoded, 16, { mode: "words" });
    expect(decoded).toEqual(bytes);
  });

  it("encodes and decodes all 0xFF", () => {
    const bytes = new Uint8Array(16).fill(0xff);
    const encoded = encode(bytes, { mode: "words" });
    const decoded = decode(encoded, 16, { mode: "words" });
    expect(decoded).toEqual(bytes);
  });

  it("produces exactly 12 words for 128 bits", () => {
    const encoded = generate({ bits: 128, mode: "words" });
    const words = encoded.split(" ");
    expect(words.length).toBe(12);
  });

  it("produces 6 words for 64 bits", () => {
    const encoded = generate({ bits: 64, mode: "words" });
    const words = encoded.split(" ");
    expect(words.length).toBe(6);
  });
});

describe("dense mode roundtrip", () => {
  it("encodes and decodes 128-bit values", () => {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    const encoded = encode(bytes, { mode: "dense" });
    const decoded = decode(encoded, 16, { mode: "dense" });
    expect(decoded).toEqual(bytes);
  });

  it("produces 16 PascalCase fragments for 128 bits", () => {
    const encoded = generate({ bits: 128, mode: "dense" });
    const fragments = encoded.match(/[A-Z][a-z]*/g)!;
    expect(fragments.length).toBe(16);
  });
});

describe("hex mode roundtrip", () => {
  it("encodes and decodes", () => {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    const encoded = encode(bytes, { mode: "hex" });
    const decoded = decode(encoded, 16, { mode: "hex" });
    expect(decoded).toEqual(bytes);
  });
});

describe("UUID interop", () => {
  it("roundtrips a UUID through words mode", () => {
    const uuid = "550e8400-e29b-41d4-a716-446655440000";
    const tokenId = fromUuid(uuid);
    const back = toUuid(tokenId);
    expect(back).toBe(uuid);
  });

  it("roundtrips a UUID through dense mode", () => {
    const uuid = "550e8400-e29b-41d4-a716-446655440000";
    const tokenId = fromUuid(uuid, { mode: "dense" });
    const back = toUuid(tokenId, { mode: "dense" });
    expect(back).toBe(uuid);
  });
});

describe("tokenCost", () => {
  it("reports 12 words for 128-bit words mode", () => {
    const cost = tokenCost(128, "words");
    expect(cost.symbols).toBe(12);
    expect(cost.bitsPerSymbol).toBe(11);
  });

  it("reports 16 symbols for 128-bit dense mode", () => {
    const cost = tokenCost(128, "dense");
    expect(cost.symbols).toBe(16);
    expect(cost.bitsPerSymbol).toBe(8);
  });

  it("reports 32 hex chars for 128-bit hex mode", () => {
    const cost = tokenCost(128, "hex");
    expect(cost.symbols).toBe(32);
  });
});

describe("generate", () => {
  it("produces unique IDs", () => {
    const ids = new Set(Array.from({ length: 100 }, () => generate()));
    expect(ids.size).toBe(100);
  });
});
