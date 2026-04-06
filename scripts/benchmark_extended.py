#!/usr/bin/env python3
"""
Extended benchmark — test larger vocab sizes and find the theoretical ceiling.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import secrets
import sys
import time
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def load_tokenizers():
    loaded = {}
    try:
        import tiktoken
        for name, enc_name in [("gpt4", "cl100k_base"), ("gpt4o", "o200k_base")]:
            loaded[name] = ("tiktoken", tiktoken.get_encoding(enc_name))
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer
        for name, model in [("gemma2", "google/gemma-2-2b"),
                            ("mistral", "mistralai/Mistral-7B-v0.3"),
                            ("qwen2", "Qwen/Qwen2.5-7B")]:
            try:
                loaded[name] = ("hf", AutoTokenizer.from_pretrained(model, trust_remote_code=True))
            except Exception:
                pass
    except ImportError:
        pass
    return loaded


def count_tokens(tokenizers, text):
    counts = {}
    for name, (typ, engine) in tokenizers.items():
        if typ == "tiktoken":
            counts[name] = len(engine.encode(text))
        else:
            counts[name] = len(engine.encode(text, add_special_tokens=False))
    return counts


def bytes_to_words(data, wordlist):
    base = len(wordlist)
    bpw = math.log2(base)
    wc = math.ceil(len(data) * 8 / bpw)
    value = int.from_bytes(data, "big")
    indices = []
    for _ in range(wc):
        indices.append(value % base)
        value //= base
    indices.reverse()
    return " ".join(wordlist[i] for i in indices)


def main():
    print("Loading tokenizers...", flush=True)
    tokenizers = load_tokenizers()
    print(f"  Loaded: {', '.join(tokenizers.keys())}\n")

    # Load word lists
    intersection = json.loads(Path("scripts/output/intersection.json").read_text(encoding="utf-8"))
    all_tokens = intersection["tokens"]

    # BIP39
    bip39 = Path("scripts/output/bip39_english.txt").read_text(encoding="utf-8").strip().split("\n")

    # Build candidate pools at different restriction levels
    # Pool 1: only lowercase alpha with space-form (safe for space-separated IDs)
    safe_words = [t["text"] for t in all_tokens
                  if t["text"].isalpha() and t["text"].islower()
                  and t["has_space_form"] and len(t["text"]) >= 3]

    # Pool 2: all alphanumeric tokens with space-form
    alnum_tokens = [t["text"] for t in all_tokens
                    if t["text"].isalnum() and t["has_space_form"]]

    # Pool 3: everything with space-form
    all_spaced = [t["text"] for t in all_tokens if t["has_space_form"]]

    print(f"Cross-model single tokens: {len(all_tokens)}")
    print(f"  With space-form verified:")
    print(f"    Lowercase alpha (3+ chars): {len(safe_words)}")
    print(f"    All alphanumeric:           {len(alnum_tokens)}")
    print(f"    Everything:                 {len(all_spaced)}")

    # What list sizes are possible?
    print(f"\n== Achievable list sizes ==")
    for pool_name, pool in [("lowercase words", safe_words),
                            ("alphanumeric", alnum_tokens),
                            ("all tokens", all_spaced)]:
        for size in [256, 512, 1024, 2048, 4096, 8192]:
            if len(pool) >= size:
                bpw = math.log2(size)
                words_needed = math.ceil(128 / bpw)
                print(f"  {pool_name:>18} @ {size:>5} = {bpw:.0f} bits/word = {words_needed} words per UUID")

    # Benchmark each achievable configuration
    num_samples = 200
    samples = [secrets.token_bytes(16) for _ in range(num_samples)]

    configs = [
        ("Hex UUID (dashed)",   lambda d: '-'.join([d.hex()[:8], d.hex()[8:12], d.hex()[12:16], d.hex()[16:20], d.hex()[20:]])),
        ("BIP39 (2048)",        lambda d: bytes_to_words(d, bip39)),
        ("TokID words/2048",    lambda d: bytes_to_words(d, safe_words[:2048])),
    ]

    if len(safe_words) >= 4096:
        configs.append(("TokID words/4096", lambda d: bytes_to_words(d, safe_words[:4096])))

    if len(alnum_tokens) >= 4096:
        configs.append(("TokID alnum/4096", lambda d: bytes_to_words(d, alnum_tokens[:4096])))

    if len(alnum_tokens) >= 8192:
        configs.append(("TokID alnum/8192", lambda d: bytes_to_words(d, alnum_tokens[:8192])))
    elif len(all_spaced) >= 8192:
        configs.append(("TokID all/8192", lambda d: bytes_to_words(d, all_spaced[:8192])))

    print(f"\n== Token counts ({num_samples} random 128-bit IDs) ==\n")

    tok_names = list(tokenizers.keys())
    header = f"{'Config':<22}" + "".join(f"  {n:>8}" for n in tok_names) + "  |    avg   chars"
    print(header)
    print("-" * len(header))

    uuid_means = {}
    for label, encode_fn in configs:
        by_tok: dict[str, list[int]] = {n: [] for n in tok_names}
        char_lengths: list[int] = []
        for data in samples:
            encoded = encode_fn(data)
            char_lengths.append(len(encoded))
            for name, count in count_tokens(tokenizers, encoded).items():
                by_tok[name].append(count)

        row = f"{label:<22}"
        means = []
        for name in tok_names:
            m = sum(by_tok[name]) / num_samples
            means.append(m)
            if label == "Hex UUID (dashed)":
                uuid_means[name] = m
            row += f"  {m:>8.1f}"
        avg = sum(means) / len(means)
        avg_chars = sum(char_lengths) / len(char_lengths)
        row += f"  | {avg:>6.1f}   {avg_chars:>5.0f}"
        print(row)

    # Savings table
    print(f"\n== Savings vs UUID / vs BIP39 ==\n")
    print(f"{'Config':<22}  {'vs UUID':>10}  {'vs BIP39':>10}")
    print("-" * 48)

    # Recalculate BIP39 means
    bip39_means = {}
    for name in tok_names:
        counts = []
        for data in samples:
            encoded = bytes_to_words(data, bip39)
            c = count_tokens(tokenizers, encoded)
            counts.append(c[name])
        bip39_means[name] = sum(counts) / len(counts)

    for label, encode_fn in configs:
        if label == "Hex UUID (dashed)":
            continue
        by_tok: dict[str, list[int]] = {n: [] for n in tok_names}
        for data in samples:
            encoded = encode_fn(data)
            for name, count in count_tokens(tokenizers, encoded).items():
                by_tok[name].append(count)

        vs_uuid_pcts = []
        vs_bip39_pcts = []
        for name in tok_names:
            m = sum(by_tok[name]) / num_samples
            vs_uuid_pcts.append((1 - m / uuid_means[name]) * 100)
            vs_bip39_pcts.append((1 - m / bip39_means[name]) * 100)

        avg_vs_uuid = sum(vs_uuid_pcts) / len(vs_uuid_pcts)
        avg_vs_bip39 = sum(vs_bip39_pcts) / len(vs_bip39_pcts)
        print(f"{label:<22}  {avg_vs_uuid:>+9.1f}%  {avg_vs_bip39:>+9.1f}%")

    # Theoretical analysis
    print(f"\n== Theoretical ceiling ==")
    print(f"  Total cross-model tokens with space-form: {len(all_spaced)}")
    if len(all_spaced) > 0:
        max_bits = math.log2(len(all_spaced))
        min_words = math.ceil(128 / max_bits)
        print(f"  If we used ALL {len(all_spaced)} as vocabulary:")
        print(f"    {max_bits:.1f} bits/token, {min_words} tokens per 128-bit ID")
        print(f"  Nearest power-of-2 below: {2**int(max_bits)} ({int(max_bits)} bits/token, {math.ceil(128/int(max_bits))} tokens)")

    # Show example IDs from the 4096 list
    if len(safe_words) >= 4096:
        print(f"\n== Example 4096-word IDs ==")
        wl = safe_words[:4096]
        for i in range(3):
            data = secrets.token_bytes(16)
            encoded = bytes_to_words(data, wl)
            words = encoded.split()
            print(f"  {encoded}")
            print(f"    ({len(words)} words, {len(encoded)} chars)")


if __name__ == "__main__":
    main()
