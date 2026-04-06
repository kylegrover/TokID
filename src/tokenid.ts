import { encodeToIndices, decodeFromIndices, symbolCount } from "./codec.js";
import { WORDS } from "./words.js";
import { DENSE_TOKENS, denseEncode, denseDecode } from "./dense.js";
import { randomBytes } from "node:crypto";

// ── Types ────────────────────────────────────────────────────────────

export type Mode = "words" | "dense" | "hex";

export interface GenerateOptions {
  /** Number of random bits. Default: 128. */
  bits?: number;
  /** Encoding mode. Default: "words". */
  mode?: Mode;
  /** Custom word list (overrides built-in for "words" mode). Must be a power of 2 in length. */
  wordlist?: readonly string[];
}

export interface EncodeOptions {
  mode?: Mode;
  wordlist?: readonly string[];
}

// ── Helpers ──────────────────────────────────────────────────────────

function getWordlist(opts?: { wordlist?: readonly string[] }): readonly string[] {
  const list = opts?.wordlist ?? WORDS;
  const len = list.length;
  if (len < 2 || (len & (len - 1)) !== 0) {
    throw new Error(`Word list length must be a power of 2, got ${len}`);
  }
  return list;
}

function buildIndex(list: readonly string[]): Map<string, number> {
  const map = new Map<string, number>();
  for (let i = 0; i < list.length; i++) {
    map.set(list[i], i);
  }
  return map;
}

function hexToBytes(hex: string): Uint8Array {
  const clean = hex.replace(/-/g, "");
  if (clean.length % 2 !== 0) throw new Error("Invalid hex string");
  const bytes = new Uint8Array(clean.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

// ── Encode ───────────────────────────────────────────────────────────

/** Encode raw bytes into a token-efficient string. */
export function encode(bytes: Uint8Array, opts?: EncodeOptions): string {
  const mode = opts?.mode ?? "words";

  if (mode === "hex") {
    return bytesToHex(bytes);
  }

  if (mode === "dense") {
    const indices = encodeToIndices(bytes, DENSE_TOKENS.length);
    return denseEncode(indices);
  }

  // words mode
  const list = getWordlist(opts);
  const indices = encodeToIndices(bytes, list.length);
  return indices.map((i) => list[i]).join(" ");
}

// ── Decode ───────────────────────────────────────────────────────────

/** Decode a token-efficient string back to raw bytes. */
export function decode(
  encoded: string,
  byteLength: number,
  opts?: EncodeOptions,
): Uint8Array {
  const mode = opts?.mode ?? "words";

  if (mode === "hex") {
    return hexToBytes(encoded);
  }

  if (mode === "dense") {
    const indices = denseDecode(encoded);
    return decodeFromIndices(indices, DENSE_TOKENS.length, byteLength);
  }

  // words mode
  const list = getWordlist(opts);
  const index = buildIndex(list);
  const words = encoded.split(" ");
  const indices = words.map((w) => {
    const idx = index.get(w);
    if (idx === undefined) throw new Error(`Unknown word: "${w}"`);
    return idx;
  });
  return decodeFromIndices(indices, list.length, byteLength);
}

// ── Generate ─────────────────────────────────────────────────────────

/** Generate a random token-efficient ID. */
export function generate(opts?: GenerateOptions): string {
  const bits = opts?.bits ?? 128;
  const byteLen = Math.ceil(bits / 8);
  const bytes = randomBytes(byteLen);
  return encode(bytes, opts);
}

// ── UUID interop ─────────────────────────────────────────────────────

/** Encode a UUID string (with or without dashes) as a token ID. */
export function fromUuid(uuid: string, opts?: EncodeOptions): string {
  const bytes = hexToBytes(uuid);
  if (bytes.length !== 16) throw new Error("UUID must be 16 bytes");
  return encode(bytes, opts);
}

/** Decode a token ID back to a UUID string (with dashes). */
export function toUuid(encoded: string, opts?: EncodeOptions): string {
  const bytes = decode(encoded, 16, opts);
  const hex = bytesToHex(bytes);
  return [
    hex.slice(0, 8),
    hex.slice(8, 12),
    hex.slice(12, 16),
    hex.slice(16, 20),
    hex.slice(20, 32),
  ].join("-");
}

// ── Stats ────────────────────────────────────────────────────────────

/** Return the expected token cost for a given bit size and mode. */
export function tokenCost(
  bits: number,
  mode: Mode,
  opts?: { wordlist?: readonly string[] },
): {
  symbols: number;
  bitsPerSymbol: number;
  description: string;
} {
  if (mode === "hex") {
    // Hex chars are unpredictable in tokenizers; estimate ~2 chars per token
    const chars = Math.ceil(bits / 4);
    return {
      symbols: chars,
      bitsPerSymbol: 4,
      description: `${chars} hex chars, ~${Math.ceil(chars / 2)}-${chars} tokens (tokenizer-dependent)`,
    };
  }

  if (mode === "dense") {
    const count = symbolCount(bits, DENSE_TOKENS.length);
    const bps = Math.log2(DENSE_TOKENS.length);
    return {
      symbols: count,
      bitsPerSymbol: bps,
      description: `${count} PascalCase fragments, ~${count} tokens (experimental, tokenizer-dependent)`,
    };
  }

  // words
  const list = getWordlist(opts);
  const count = symbolCount(bits, list.length);
  const bps = Math.log2(list.length);
  return {
    symbols: count,
    bitsPerSymbol: bps,
    description: `${count} words, ${count} tokens (guaranteed, 1 token per word)`,
  };
}
