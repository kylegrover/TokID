#!/usr/bin/env python3
"""
TokID Token Extractor

Loads tokenizer vocabularies from major LLMs, finds strings that encode as
exactly one token across ALL of them, ranks by length, and outputs word lists.

Usage:
    python scripts/extract.py                          # run with all available tokenizers
    python scripts/extract.py --min-models 3           # keep tokens in at least 3 of N tokenizers
    python scripts/extract.py --skip llama3,gemma2     # skip specific tokenizers
    python scripts/extract.py --verify src/words.ts    # verify existing word list

Requires: pip install -r scripts/requirements.txt
Some HuggingFace models are gated — run `huggingface-cli login` first and
accept model licenses at huggingface.co.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Force UTF-8 on Windows (avoid cp1252 encoding errors)
import sys as _sys
if _sys.stdout.encoding != "utf-8":
    _sys.stdout = io.TextIOWrapper(_sys.stdout.buffer, encoding="utf-8", errors="replace")
    _sys.stderr = io.TextIOWrapper(_sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Tokenizer registry ────────────────────────────────────────────────

TOKENIZER_DEFS: list[dict] = [
    {
        "name": "gpt4",
        "type": "tiktoken",
        "encoding": "cl100k_base",
        "desc": "GPT-4 / GPT-3.5-turbo (100k vocab)",
    },
    {
        "name": "gpt4o",
        "type": "tiktoken",
        "encoding": "o200k_base",
        "desc": "GPT-4o / o1 / o3 (200k vocab)",
    },
    {
        "name": "llama3",
        "type": "huggingface",
        "model": "meta-llama/Llama-3.1-8B",
        "desc": "Llama 3.1 (128k vocab, gated)",
    },
    {
        "name": "gemma2",
        "type": "huggingface",
        "model": "google/gemma-2-2b",
        "desc": "Gemma 2 (256k vocab, gated)",
    },
    {
        "name": "mistral",
        "type": "huggingface",
        "model": "mistralai/Mistral-7B-v0.3",
        "desc": "Mistral 7B v0.3 (32k vocab)",
    },
    {
        "name": "qwen2",
        "type": "huggingface",
        "model": "Qwen/Qwen2.5-7B",
        "desc": "Qwen 2.5 (152k vocab)",
    },
]

# ── Data types ────────────────────────────────────────────────────────

@dataclass
class LoadedTokenizer:
    name: str
    desc: str
    type: str
    vocab_size: int
    # For tiktoken: the encoding object.  For HF: the tokenizer object.
    engine: object
    # Set of "clean" strings that exist as single tokens in this tokenizer's vocab.
    vocab_strings: set[str] = field(default_factory=set)


@dataclass
class TokenCandidate:
    text: str
    length: int
    models: list[str]             # which models it's verified in
    model_count: int
    is_alpha: bool                # purely a-zA-Z
    is_lower_alpha: bool          # purely a-z
    is_alnum: bool                # a-zA-Z0-9
    has_space_form: bool = False  # " "+text is also single-token in all models
    tier: int = 99                # ranking tier (lower = better)

    def sort_key(self):
        return (
            -self.model_count,      # more models first
            self.tier,              # lower tier first
            self.length,            # shorter first
            not self.is_lower_alpha,  # lowercase alpha preferred
            not self.is_alpha,
            not self.is_alnum,
            self.text,              # alphabetical tiebreak
        )


# ── Tokenizer loading ────────────────────────────────────────────────

def load_tiktoken(name: str, encoding_name: str, desc: str) -> LoadedTokenizer | None:
    try:
        import tiktoken
    except ImportError:
        print(f"  SKIP {name}: tiktoken not installed")
        return None

    try:
        enc = tiktoken.get_encoding(encoding_name)
    except Exception as e:
        print(f"  SKIP {name}: {e}")
        return None

    tok = LoadedTokenizer(
        name=name, desc=desc, type="tiktoken",
        vocab_size=enc.n_vocab, engine=enc,
    )

    # Extract all vocab entries as UTF-8 strings
    for token_id in range(enc.n_vocab):
        try:
            raw = enc.decode_single_token_bytes(token_id)
            text = raw.decode("utf-8")
            tok.vocab_strings.add(text)
        except (KeyError, UnicodeDecodeError):
            pass

    return tok


def load_huggingface(name: str, model: str, desc: str) -> LoadedTokenizer | None:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print(f"  SKIP {name}: transformers not installed")
        return None

    try:
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    except OSError as e:
        msg = str(e)
        if "gated" in msg.lower() or "access" in msg.lower():
            print(f"  SKIP {name}: model is gated — accept license at https://huggingface.co/{model}")
        else:
            print(f"  SKIP {name}: {msg[:120]}")
        return None
    except Exception as e:
        print(f"  SKIP {name}: {e}")
        return None

    raw_vocab: dict[str, int] = tokenizer.get_vocab()
    tok = LoadedTokenizer(
        name=name, desc=desc, type="huggingface",
        vocab_size=len(raw_vocab), engine=tokenizer,
    )

    # Normalize token strings: strip SentencePiece ▁ and GPT-2 Ġ prefixes
    for token_str in raw_vocab:
        clean = token_str
        # SentencePiece leading-space marker
        clean = clean.replace("\u2581", "")
        # GPT-2 / RoBERTa Ġ marker (byte 0xC4 0xA0 → space)
        clean = clean.replace("\u0120", "")
        if clean:
            tok.vocab_strings.add(clean)

    return tok


def load_tokenizers(skip: set[str]) -> list[LoadedTokenizer]:
    loaded: list[LoadedTokenizer] = []
    for defn in TOKENIZER_DEFS:
        name = defn["name"]
        if name in skip:
            print(f"  SKIP {name}: excluded by --skip")
            continue

        print(f"  Loading {name} ({defn['desc']})... ", end="", flush=True)
        t0 = time.time()

        if defn["type"] == "tiktoken":
            tok = load_tiktoken(name, defn["encoding"], defn["desc"])
        else:
            tok = load_huggingface(name, defn["model"], defn["desc"])

        if tok:
            elapsed = time.time() - t0
            print(f"OK — {tok.vocab_size:,} tokens, {len(tok.vocab_strings):,} unique strings ({elapsed:.1f}s)")
            loaded.append(tok)
        else:
            print()  # newline after SKIP messages

    return loaded


# ── Verification: does encoding a string produce exactly 1 token? ─────

def verify_single_token_tiktoken(enc, text: str) -> bool:
    try:
        tokens = enc.encode(text)
        return len(tokens) == 1
    except Exception:
        return False


def verify_single_token_hf(tokenizer, text: str) -> bool:
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return len(tokens) == 1
    except Exception:
        return False


def verify_single_token(tok: LoadedTokenizer, text: str) -> bool:
    if tok.type == "tiktoken":
        return verify_single_token_tiktoken(tok.engine, text)
    else:
        return verify_single_token_hf(tok.engine, text)


# ── Filtering ─────────────────────────────────────────────────────────

def is_printable_ascii(s: str) -> bool:
    return all(32 <= ord(c) < 127 for c in s)


def classify_tier(s: str) -> int:
    """
    Tier 1: single digit or single lowercase letter (most useful for dense mode)
    Tier 2: lowercase alpha word, 2-8 chars (most useful for words mode)
    Tier 3: mixed case alpha word
    Tier 4: alphanumeric string
    Tier 5: printable ASCII with punctuation/symbols
    Tier 9: non-ASCII
    """
    if not s:
        return 99
    if len(s) == 1:
        if s.isdigit() or s.islower():
            return 1
        if s.isalpha():
            return 2
        if is_printable_ascii(s):
            return 5
        return 9
    if s.isalpha():
        if s.islower() and len(s) <= 8:
            return 2
        if s.islower():
            return 3
        return 3
    if s.isalnum():
        return 4
    if is_printable_ascii(s):
        return 5
    return 9


# Characters that would break TokID's encode/decode (used as delimiters or
# would interfere with parsing).
BAD_CHARS = set(" \t\n\r\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f")
BAD_PREFIXES = {"<", "[", "{"}  # likely special/control tokens


def is_usable_token(s: str) -> bool:
    """Filter out tokens that are unusable for IDs."""
    if not s or len(s) > 20:
        return False
    if any(c in BAD_CHARS for c in s):
        return False
    # Skip tokens that look like special/control tokens
    if s.startswith(("<|", "<s>", "</s>", "[CLS]", "[SEP]", "[PAD]", "[MASK]")):
        return False
    if s.startswith("<") and s.endswith(">"):
        return False
    # Skip pure whitespace
    if not s.strip():
        return False
    return True


# ── Core extraction ───────────────────────────────────────────────────

def extract(
    tokenizers: list[LoadedTokenizer],
    min_models: int,
) -> list[TokenCandidate]:
    """Find strings that are single tokens in at least min_models tokenizers."""

    # Step 1: collect candidate strings from vocab intersection
    print(f"\n== Finding candidates present in at least {min_models}/{len(tokenizers)} vocabularies ==")

    # Count how many vocabs contain each string
    string_counts: dict[str, int] = {}
    for tok in tokenizers:
        for s in tok.vocab_strings:
            if is_usable_token(s):
                string_counts[s] = string_counts.get(s, 0) + 1

    # Keep strings in enough vocabs
    candidates = {s for s, c in string_counts.items() if c >= min_models}
    print(f"  {len(string_counts):,} total unique usable strings across all vocabs")
    print(f"  {len(candidates):,} present in >= {min_models} vocabularies")

    # Step 2: verify by actually encoding each candidate
    print(f"\n== Verifying single-token encoding ({len(candidates):,} candidates × {len(tokenizers)} tokenizers) ==")

    results: list[TokenCandidate] = []
    verified_count = 0
    batch_size = 5000
    sorted_candidates = sorted(candidates)

    for i in range(0, len(sorted_candidates), batch_size):
        batch = sorted_candidates[i:i + batch_size]
        for s in batch:
            verified_in: list[str] = []
            space_verified_in: list[str] = []

            for tok in tokenizers:
                if verify_single_token(tok, s):
                    verified_in.append(tok.name)
                if verify_single_token(tok, " " + s):
                    space_verified_in.append(tok.name)

            if len(verified_in) >= min_models:
                is_alpha = s.isalpha()
                tc = TokenCandidate(
                    text=s,
                    length=len(s),
                    models=verified_in,
                    model_count=len(verified_in),
                    is_alpha=is_alpha,
                    is_lower_alpha=is_alpha and s.islower(),
                    is_alnum=s.isalnum(),
                    has_space_form=len(space_verified_in) >= min_models,
                    tier=classify_tier(s),
                )
                results.append(tc)

        verified_count += len(batch)
        pct = verified_count / len(sorted_candidates) * 100
        print(f"  verified {verified_count:,}/{len(sorted_candidates):,} ({pct:.0f}%) — {len(results):,} passed so far", end="\r")

    print()  # clear the \r line

    results.sort(key=lambda c: c.sort_key())
    return results


# ── Output ────────────────────────────────────────────────────────────

def _write(path: Path, text: str):
    """Write text with explicit UTF-8 encoding (Windows-safe)."""
    path.write_text(text, encoding="utf-8")


def write_outputs(results: list[TokenCandidate], out_dir: Path, tokenizer_names: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Full ranked list (JSON) ==
    full_path = out_dir / "intersection.json"
    full_data = {
        "tokenizers": tokenizer_names,
        "total": len(results),
        "tokens": [
            {
                "text": c.text,
                "length": c.length,
                "models": c.models,
                "model_count": c.model_count,
                "tier": c.tier,
                "has_space_form": c.has_space_form,
            }
            for c in results
        ],
    }
    _write(full_path, json.dumps(full_data, indent=2, ensure_ascii=False))
    print(f"  {full_path} — {len(results):,} tokens")

    # Two tracks: "raw" (all lowercase alpha tokens) and "readable" (likely real words)
    VOWELS = set("aeiou")
    CONSONANTS = set("bcdfghjklmnpqrstvwxyz")

    def word_score(s: str) -> float:
        """
        Score how 'word-like' a token is. Higher = more word-like.
        Returns 0 for tokens that should be excluded from readable lists.

        Scoring factors:
        - Must have at least one vowel and one consonant
        - Prefer 4-8 character length (sweet spot for real words)
        - Penalize very short tokens (3 chars) unless they're common words
        - Penalize tokens that end mid-syllable (likely BPE fragments)
        - Reward tokens that end on natural word endings
        """
        if len(s) < 3:
            return 0
        if len(set(s)) == 1:  # "aaa"
            return 0

        vowel_count = sum(1 for c in s if c in VOWELS)
        consonant_count = sum(1 for c in s if c in CONSONANTS)

        # Must have both vowels and consonants
        if vowel_count == 0 or consonant_count == 0:
            return 0

        score = 1.0

        # Length preference: 4-8 chars is ideal
        if len(s) >= 4:
            score += 1.0
        if len(s) >= 5:
            score += 0.5
        if len(s) > 8:
            score -= 0.3 * (len(s) - 8)

        # Natural word endings get a bonus
        GOOD_ENDINGS = {"ed", "er", "ly", "le", "al", "ty", "ry", "ny",
                        "ce", "se", "te", "ve", "ne", "de", "ge", "me",
                        "ke", "pe", "ow", "ay", "ey", "oy", "aw",
                        "an", "en", "in", "on", "un", "or", "ar",
                        "us", "es", "is", "os", "as",
                        "ic", "id", "it", "et", "at", "ot", "ut",
                        "nd", "nk", "ng", "nt", "st", "ft", "ct",
                        "ll", "ss", "ck", "sh", "th", "ch",
                        "ful", "ble", "tion", "ness", "ment", "ing",
                        "ous", "ive", "ant", "ent", "ist", "ism",
                        "ity", "age", "ure", "ard", "ory", "ery"}
        for ending in GOOD_ENDINGS:
            if s.endswith(ending) and len(s) > len(ending):
                score += 1.5
                break

        # Penalize tokens that look like truncated BPE fragments:
        # ending with a single consonant after a vowel-consonant isn't bad,
        # but ending with a consonant cluster mid-word is suspicious
        BAD_ENDINGS = {"bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr",
                       "pl", "pr", "sl", "sm", "sn", "sp", "sq", "str",
                       "tr", "tw", "wr", "scr", "spl", "spr",
                       "ph", "qu", "sch", "thr"}
        for ending in BAD_ENDINGS:
            if s.endswith(ending):
                score -= 2.0
                break

        # Penalize very short tokens (likely fragments)
        if len(s) == 3 and score < 2.0:
            score -= 0.5

        # Vowel ratio: real words tend to have 30-60% vowels
        ratio = vowel_count / len(s)
        if 0.25 <= ratio <= 0.65:
            score += 0.5

        return score

    raw_words = [c for c in results if c.is_lower_alpha and c.has_space_form and c.length >= 3]

    # Score and filter readable words
    scored_readable: list[tuple[float, TokenCandidate]] = []
    for c in raw_words:
        sc = word_score(c.text)
        if sc > 1.0:  # threshold: must look reasonably word-like
            scored_readable.append((sc, c))

    # Sort by score (descending), then length (ascending), then alpha
    scored_readable.sort(key=lambda pair: (-pair[0], pair[1].length, pair[1].text))
    readable = [c for _, c in scored_readable]

    # Emit both tracks
    for label, pool in [("raw", raw_words), ("readable", readable)]:
        for size in [256, 512, 1024, 2048, 4096, 8192]:
            if len(pool) < size:
                print(f"  {label}_{size}: only {len(pool)} available (skipped)")
                continue
            subset = pool[:size]
            subset_sorted = sorted(subset, key=lambda c: c.text)

            path_json = out_dir / f"{label}_{size}.json"
            _write(path_json, json.dumps([c.text for c in subset_sorted], indent=2))

            path_ts = out_dir / f"{label}_{size}.ts"
            lines = [f'export const WORDS_{size}: readonly string[] = [']
            row: list[str] = []
            for c in subset_sorted:
                row.append(f'"{c.text}"')
                if len(row) == 8:
                    lines.append("  " + ", ".join(row) + ",")
                    row = []
            if row:
                lines.append("  " + ", ".join(row) + ",")
            lines.append("] as const;")
            lines.append(f"// {size} words, {math.log2(size):.0f} bits/word, "
                          f"{math.ceil(128 / math.log2(size))} words per 128-bit ID")
            lines.append("")
            _write(path_ts, "\n".join(lines))

            print(f"  {label}_{size}.json + .ts — {size} words, "
                  f"{math.log2(size):.0f} bits/word")

    # Dense list: shortest tokens (any printable), for dense mode
    dense_candidates = [c for c in results if c.is_alnum and c.length <= 4]
    for size in [256, 512, 1024]:
        if len(dense_candidates) < size:
            print(f"  dense_{size}: only {len(dense_candidates)} available (skipped)")
            continue
        subset = dense_candidates[:size]
        path = out_dir / f"dense_{size}.json"
        _write(path, json.dumps(
            [c.text for c in sorted(subset, key=lambda c: c.text)],
            indent=2,
        ))
        print(f"  dense_{size}.json — {size} short tokens")

    # Summary stats
    stats_path = out_dir / "stats.txt"
    lines = ["TokID Token Extraction Summary", "=" * 40, ""]
    lines.append(f"Tokenizers: {', '.join(tokenizer_names)}")
    lines.append(f"Total verified cross-model tokens: {len(results):,}")
    lines.append("")
    lines.append("By tier:")
    tier_counts: dict[int, int] = {}
    for c in results:
        tier_counts[c.tier] = tier_counts.get(c.tier, 0) + 1
    tier_labels = {
        1: "single chars (digit/lowercase)",
        2: "lowercase words (2-8 chars)",
        3: "alpha words (mixed/long)",
        4: "alphanumeric",
        5: "printable ASCII w/ symbols",
        9: "non-ASCII / other",
    }
    for tier in sorted(tier_counts):
        label = tier_labels.get(tier, "unknown")
        lines.append(f"  Tier {tier} ({label}): {tier_counts[tier]:,}")
    lines.append("")
    lines.append("By length:")
    len_counts: dict[int, int] = {}
    for c in results:
        len_counts[c.length] = len_counts.get(c.length, 0) + 1
    for length in sorted(len_counts):
        lines.append(f"  {length} chars: {len_counts[length]:,}")
    lines.append("")
    lines.append("Word list availability:")
    lines.append(f"  Raw (all lowercase alpha, 3+ chars): {len(raw_words):,}")
    lines.append(f"  Readable (has vowel, no pure fragments): {len(readable):,}")
    for label, pool in [("raw", raw_words), ("readable", readable)]:
        lines.append(f"  {label}:")
        for size in [256, 512, 1024, 2048, 4096, 8192]:
            ok = "OK" if len(pool) >= size else f"NEED {size - len(pool)} MORE"
            lines.append(f"    {size:>5}: {ok}")
    _write(stats_path, "\n".join(lines))
    print(f"  {stats_path}")


# ── Verify mode ───────────────────────────────────────────────────────

def run_verify(filepath: str, tokenizers: list[LoadedTokenizer]):
    """Verify that every word in an existing word list is a single token."""
    path = Path(filepath)
    text = path.read_text(encoding="utf-8")

    # Extract words from .ts or .json
    if path.suffix == ".ts":
        words = re.findall(r'"([a-z]+)"', text)
    elif path.suffix == ".json":
        words = json.loads(text)
    else:
        words = text.strip().split("\n")

    print(f"\nVerifying {len(words)} words from {filepath}")
    print(f"Against {len(tokenizers)} tokenizers: {', '.join(t.name for t in tokenizers)}\n")

    failures: list[tuple[str, str, str]] = []
    for i, word in enumerate(words):
        for tok in tokenizers:
            # Test bare word
            if not verify_single_token(tok, word):
                failures.append((word, tok.name, "bare"))
            # Test with leading space (as it appears in space-separated lists)
            if not verify_single_token(tok, " " + word):
                failures.append((word, tok.name, "spaced"))

        if (i + 1) % 200 == 0:
            print(f"  checked {i + 1}/{len(words)}...", end="\r")

    print()
    if not failures:
        print(f"  ALL {len(words)} words verified as single tokens in all models!")
    else:
        print(f"  {len(failures)} failures:")
        # Group by word
        by_word: dict[str, list[tuple[str, str]]] = {}
        for word, model, form in failures:
            by_word.setdefault(word, []).append((model, form))
        for word, issues in sorted(by_word.items()):
            models = ", ".join(f"{m}({f})" for m, f in issues)
            print(f"    {word}: {models}")


# ── CLI ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="TokID Token Extractor — find cross-model single tokens",
    )
    parser.add_argument(
        "--min-models", type=int, default=0,
        help="Keep tokens in at least N models (default: all loaded models)",
    )
    parser.add_argument(
        "--skip", type=str, default="",
        help="Comma-separated tokenizer names to skip (e.g. 'llama3,gemma2')",
    )
    parser.add_argument(
        "--out", type=str, default="scripts/output",
        help="Output directory (default: scripts/output)",
    )
    parser.add_argument(
        "--verify", type=str, default=None,
        help="Verify an existing word list file instead of extracting",
    )
    args = parser.parse_args()

    skip = set(s.strip() for s in args.skip.split(",") if s.strip())

    print("== Loading tokenizers ==")
    tokenizers = load_tokenizers(skip)

    if len(tokenizers) < 2:
        print("\nERROR: Need at least 2 tokenizers. Check dependencies and model access.")
        print("  pip install tiktoken transformers sentencepiece")
        print("  huggingface-cli login")
        sys.exit(1)

    min_models = args.min_models if args.min_models > 0 else len(tokenizers)
    min_models = min(min_models, len(tokenizers))
    names = [t.name for t in tokenizers]

    if args.verify:
        run_verify(args.verify, tokenizers)
        return

    results = extract(tokenizers, min_models)

    print(f"\n== Writing output to {args.out}/ ==")
    write_outputs(results, Path(args.out), names)

    # Print a quick summary to the console
    VOWELS = set("aeiou")
    alpha_words = [c for c in results if c.is_lower_alpha and c.has_space_form and c.length >= 3]
    readable = [c for c in alpha_words if any(ch in VOWELS for ch in c.text) and len(set(c.text)) > 1]
    print(f"\n== Done ==")
    print(f"  {len(results):,} total cross-model tokens")
    print(f"  {len(alpha_words):,} raw candidates (all lowercase alpha, 3+ chars)")
    print(f"  {len(readable):,} readable candidates (has vowel, not a pure fragment)")
    if readable:
        sample = readable[:8]
        print(f"  Top 8 readable: {', '.join(c.text for c in sample)}")
    for size in [2048, 4096, 8192]:
        if len(readable) >= size:
            bpw = math.log2(size)
            wpid = math.ceil(128 / bpw)
            print(f"  -> readable_{size} available: {bpw:.0f} bits/word, {wpid} words per UUID")


if __name__ == "__main__":
    main()
