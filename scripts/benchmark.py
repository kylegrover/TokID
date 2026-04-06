#!/usr/bin/env python3
"""
TokID Benchmark — measure actual token cost of different ID encodings
across multiple LLM tokenizers.

Compares: Hex UUID, Base64, BIP39, TokID words, TokID dense

Usage: .venv/Scripts/python scripts/benchmark.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import secrets
import sys
import time
import uuid
from pathlib import Path

# Force UTF-8 on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Load tokenizers (reuse extract.py's approach) ─────────────────────

def load_tokenizers():
    loaded = {}

    try:
        import tiktoken
        for name, enc_name in [("gpt4", "cl100k_base"), ("gpt4o", "o200k_base")]:
            enc = tiktoken.get_encoding(enc_name)
            loaded[name] = ("tiktoken", enc)
            print(f"  {name}: OK")
    except Exception as e:
        print(f"  tiktoken: {e}")

    try:
        from transformers import AutoTokenizer
        hf_models = [
            ("gemma2", "google/gemma-2-2b"),
            ("mistral", "mistralai/Mistral-7B-v0.3"),
            ("qwen2", "Qwen/Qwen2.5-7B"),
        ]
        for name, model in hf_models:
            try:
                tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
                loaded[name] = ("hf", tok)
                print(f"  {name}: OK")
            except Exception as e:
                print(f"  {name}: SKIP ({str(e)[:60]})")
    except ImportError:
        print("  transformers: not installed")

    return loaded


def count_tokens(tokenizers: dict, text: str) -> dict[str, int]:
    """Count tokens for a string across all loaded tokenizers."""
    counts = {}
    for name, (typ, engine) in tokenizers.items():
        if typ == "tiktoken":
            counts[name] = len(engine.encode(text))
        else:
            counts[name] = len(engine.encode(text, add_special_tokens=False))
    return counts


# ── ID encoding formats ───────────────────────────────────────────────

def encode_hex_uuid(data: bytes) -> str:
    """Standard UUID with dashes: 550e8400-e29b-41d4-a716-446655440000"""
    h = data.hex()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def encode_hex_bare(data: bytes) -> str:
    """Hex without dashes: 550e8400e29b41d4a716446655440000"""
    return data.hex()


def encode_base64(data: bytes) -> str:
    """Base64 encoding: VQ6EAOKbQdSnFkRmVUQAAA=="""
    return base64.b64encode(data).decode("ascii")


def encode_base64url(data: bytes) -> str:
    """URL-safe Base64 without padding: VQ6EAOKbQdSnFkRmVUQAAA"""
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def bytes_to_words(data: bytes, wordlist: list[str]) -> str:
    """Encode bytes as space-separated words using base conversion."""
    import math
    base = len(wordlist)
    bits_per_word = math.log2(base)
    word_count = math.ceil(len(data) * 8 / bits_per_word)

    value = int.from_bytes(data, "big")
    indices = []
    for _ in range(word_count):
        indices.append(value % base)
        value //= base
    indices.reverse()
    return " ".join(wordlist[i] for i in indices)


def load_bip39_wordlist() -> list[str]:
    """Load the BIP39 English word list."""
    # Try local cache first
    cache = Path("scripts/output/bip39_english.txt")
    if cache.exists():
        return cache.read_text(encoding="utf-8").strip().split("\n")

    # Download from the BIP39 standard repo
    print("  Downloading BIP39 word list...")
    import urllib.request
    url = "https://raw.githubusercontent.com/bitcoin/bips/master/bip-0039/english.txt"
    response = urllib.request.urlopen(url)
    text = response.read().decode("utf-8")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    words = text.strip().split("\n")
    assert len(words) == 2048, f"Expected 2048 BIP39 words, got {len(words)}"
    return words


def load_tokid_wordlist() -> list[str]:
    """Load TokID's word list from src/words.ts."""
    import re
    text = Path("src/words.ts").read_text(encoding="utf-8")
    return re.findall(r'"([a-z]+)"', text)


def load_tokid_dense() -> list[str]:
    """Load TokID's dense token list from src/dense.ts."""
    import re
    text = Path("src/dense.ts").read_text(encoding="utf-8")
    return re.findall(r'"([A-Z][a-z]{2})"', text)


def encode_tokid_dense(data: bytes, tokens: list[str]) -> str:
    """Encode as PascalCase-concatenated 3-letter tokens."""
    import math
    base = len(tokens)
    bits_per = math.log2(base)
    count = math.ceil(len(data) * 8 / bits_per)

    value = int.from_bytes(data, "big")
    indices = []
    for _ in range(count):
        indices.append(value % base)
        value //= base
    indices.reverse()
    return "".join(tokens[i] for i in indices)


# ── Benchmark ─────────────────────────────────────────────────────────

def main():
    print("== Loading tokenizers ==")
    tokenizers = load_tokenizers()
    if not tokenizers:
        print("ERROR: No tokenizers loaded")
        sys.exit(1)

    print(f"\n== Loading word lists ==")
    bip39_words = load_bip39_wordlist()
    print(f"  BIP39: {len(bip39_words)} words")
    tokid_words = load_tokid_wordlist()
    print(f"  TokID words: {len(tokid_words)} words")
    tokid_dense = load_tokid_dense()
    print(f"  TokID dense: {len(tokid_dense)} tokens")

    # Generate sample 128-bit values
    num_samples = 200
    samples = [secrets.token_bytes(16) for _ in range(num_samples)]

    # Define encoding formats
    formats = {
        "Hex UUID (dashed)":  lambda d: encode_hex_uuid(d),
        "Hex (bare)":         lambda d: encode_hex_bare(d),
        "Base64":             lambda d: encode_base64(d),
        "Base64url (no pad)": lambda d: encode_base64url(d),
        "BIP39 (2048 words)": lambda d: bytes_to_words(d, bip39_words),
        "TokID words":        lambda d: bytes_to_words(d, tokid_words),
        "TokID dense":        lambda d: encode_tokid_dense(d, tokid_dense),
    }

    # Show one example of each format
    example = samples[0]
    print(f"\n== Example encodings (same 128-bit value) ==")
    for fmt_name, encode_fn in formats.items():
        encoded = encode_fn(example)
        chars = len(encoded)
        print(f"  {fmt_name}:")
        print(f"    {encoded}")
        print(f"    ({chars} chars)")

    # Benchmark: count tokens for each format across each tokenizer
    print(f"\n== Token counts ({num_samples} random 128-bit IDs, averaged) ==")

    # Collect results: format -> tokenizer -> list of counts
    results: dict[str, dict[str, list[int]]] = {}
    for fmt_name, encode_fn in formats.items():
        results[fmt_name] = {name: [] for name in tokenizers}
        for data in samples:
            encoded = encode_fn(data)
            counts = count_tokens(tokenizers, encoded)
            for name, count in counts.items():
                results[fmt_name][name].append(count)

    # Print results table
    tok_names = list(tokenizers.keys())
    header = f"{'Format':<22}" + "".join(f"  {n:>8}" for n in tok_names) + "  |    avg"
    print(f"\n{header}")
    print("-" * len(header))

    for fmt_name in formats:
        row = f"{fmt_name:<22}"
        all_means = []
        for name in tok_names:
            counts = results[fmt_name][name]
            mean = sum(counts) / len(counts)
            all_means.append(mean)
            row += f"  {mean:>8.1f}"
        overall_mean = sum(all_means) / len(all_means)
        row += f"  | {overall_mean:>6.1f}"
        print(row)

    # Savings summary
    print(f"\n== Token savings vs Hex UUID (dashed) ==")
    uuid_means = {}
    for name in tok_names:
        uuid_means[name] = sum(results["Hex UUID (dashed)"][name]) / num_samples

    for fmt_name in formats:
        if fmt_name == "Hex UUID (dashed)":
            continue
        savings = []
        for name in tok_names:
            fmt_mean = sum(results[fmt_name][name]) / num_samples
            uuid_mean = uuid_means[name]
            pct = (1 - fmt_mean / uuid_mean) * 100
            savings.append(pct)
        avg_saving = sum(savings) / len(savings)
        print(f"  {fmt_name:<22}  {avg_saving:>+5.1f}% tokens vs UUID")


if __name__ == "__main__":
    main()
