#!/usr/bin/env python3
"""Read a GGUF header and tensor table from a (possibly truncated) file.

The AitherZeal Qwen4 release is split into raw byte parts. Part00 contains the
GGUF header, metadata and the complete tensor table, so this script can inspect
it without downloading the remaining ~21.6 GB. Stdlib only.

Usage:
    python scripts/inspect-gguf-header.py models/qwen4-ternary/....part00
"""
import struct
import sys
from collections import Counter

GGUF_MAGIC = b"GGUF"

# GGML type ids -> (name, block elements, bytes per block). Only the ones we
# expect in a Qwen4/Bonsai GGUF; unknown ids are printed numerically.
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    143: ("PTQ1_0", 128, 28),  # flufy3d/llama.cpp / Bonsai; AitherZeal expert type
}

META = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
STR, ARR = 8, 9


def read(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"wanted {n} bytes, got {len(b)}")
    return b


def u32(f):
    return struct.unpack("<I", read(f, 4))[0]


def u64(f):
    return struct.unpack("<Q", read(f, 8))[0]


def s(f):
    n = u64(f)
    return read(f, n).decode("utf-8", "replace")


def value(f, t):
    if t == STR:
        return s(f)
    if t == ARR:
        et = u32(f)
        n = u64(f)
        # Skip large arrays (tokenizer vocab) but keep a marker.
        if n > 10000:
            for _ in range(n):
                value(f, et)
            return f"<array {n}>"
        return [value(f, et) for _ in range(n)]
    if t not in META:
        raise ValueError(f"unknown metadata type {t}")
    fmt, size = META[t]
    return struct.unpack("<" + fmt, read(f, size))[0]


def main(path):
    with open(path, "rb") as f:
        if read(f, 4) != GGUF_MAGIC:
            sys.exit("not a GGUF file")
        version = u32(f)
        n_tensors = u64(f)
        n_meta = u64(f)
        print(f"file       : {path}")
        print(f"version    : {version}")
        print(f"tensors    : {n_tensors}")
        print(f"metadata   : {n_meta}")

        meta = {}
        for _ in range(n_meta):
            k = s(f)
            t = u32(f)
            v = value(f, t)
            meta[k] = v

        for k in (
            "general.architecture", "general.name", "general.size_label",
            "split.no", "split.count", "split.tensors.count",
            "qwen4_moe.block_count", "qwen4_moe.embedding_length",
            "qwen4_moe.feed_forward_length", "qwen4_moe.expert_count",
            "qwen4_moe.expert_used_count", "qwen4_moe.context_length",
            "qwen4_moe.nextn_predict_layers", "qwen4_moe.attention.head_count",
            "qwen4_moe.attention.head_count_kv", "qwen4_moe.attention.key_length",
            "qwen4_moe.attention.value_length", "qwen4_moe.ssm.state_size",
        ):
            if k in meta:
                print(f"{k:38s} = {meta[k]}")

        tensors = []
        for _ in range(n_tensors):
            name = s(f)
            nd = u32(f)
            dims = [u64(f) for _ in range(nd)]
            t = u32(f)
            off = u64(f)
            tensors.append((name, dims, t, off))

        hist = Counter()
        total = 0
        rows = []
        for name, dims, t, off in tensors:
            ne = 1
            for d in dims:
                ne *= d
            tname, block, nbytes = TYPES.get(t, (f"type{t}", 1, 1))
            nb = (ne // block) * nbytes
            hist[tname] += nb
            total += nb
            rows.append((nb, name, tname, dims))

        print(f"\ntensor bytes (sum, from the table): {total/2**30:.3f} GiB")
        print("types:")
        for tname, nb in hist.most_common():
            print(f"  {tname:10s} {nb/2**30:8.3f} GiB")

        print("\ntop tensors:")
        for nb, name, tname, dims in sorted(rows, reverse=True)[:15]:
            print(f"  {nb/2**20:9.1f} MiB  {tname:8s}  {name}  {tuple(dims)}")

        print("\nMTP / expert / PLE names (first 30):")
        hits = [r for r in rows if any(k in r[1].lower() for k in ("mtp", "nextn", "expert", "ple", "ngram"))]
        for nb, name, tname, dims in hits[:30]:
            print(f"  {nb/2**20:9.1f} MiB  {tname:8s}  {name}  {tuple(dims)}")
        print(f"  ... {len(hits)} matching tensors total")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: inspect-gguf-header.py <file.gguf[.partNN]>")
    main(sys.argv[1])
