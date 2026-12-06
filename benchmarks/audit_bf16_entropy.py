#!/usr/bin/env python3
"""WP-0.2 Part A: BF16 exponent entropy & lossless hardware-compression audit.

Parses the GGUF v3 header of the target model, locates every BF16
(ggml_type == 30) tensor, reads the exact raw bytes and measures, per tensor
and per category:

  * bytes, elements, exact zeros, subnormals (exp == 0, mantissa != 0)
  * exact 8-bit exponent histogram and Shannon entropy H(exp)
  * H(sign+mantissa) (8-bit plane) to justify leaving it raw
  * theoretical ratio (8 + H(exp)) / 16
  * a) static canonical Huffman over exponents (unlimited and length-limited)
  * b) top-K dictionary + escape (K = 3/7/15/31 in 2/3/4/5-bit codes,
       escape followed by the raw 8-bit exponent); global vs per-tensor LUT
  * c) block frame-of-reference: per block of 32/64 weights store
       min exponent (8 b) + width k (4 b) + B * k-bit offsets (lossless)

Container model for every scheme: the BF16 word is split into two planes,
sign+mantissa (8 b, stored raw) and exponent (8 b, coded).  The script also
does a real bit-packed encode/decode round trip of each scheme on layer-0
hc_attn_down_inject and hc_ffn_up and checks the rebuilt BF16 bytes are
bit-identical to the GGUF bytes.

Stdlib only.  Usage:
    python benchmarks/audit_bf16_entropy.py <model.gguf> [--json out.json]
        [--rt-elems N]  (elements per round-trip tensor; 0 = whole tensor)
        [-j JOBS]       (worker processes for the scan; default = CPU count)
"""
import argparse
import heapq
import json
import math
import multiprocessing as mp
import os
import re
import struct
import sys
import time
from collections import Counter, defaultdict

BF16 = 30
TYPES = {  # id -> (block elems, bytes per block); only needed for sanity
    0: (1, 4), 1: (1, 2), 2: (32, 18), 6: (32, 22), 8: (32, 34), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 30: (1, 2), 143: (128, 28),
}
META = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
STR, ARR = 8, 9


# --------------------------------------------------------------------- GGUF
class Reader:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"wanted {n} bytes, got {len(b)}")
        return b

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.raw(8))[0]

    def str(self):
        return self.raw(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t == STR:
            return self.str()
        if t == ARR:
            et, n = self.u32(), self.u64()
            if et in META:  # fast skip of fixed-size arrays
                fmt, size = META[et]
                data = self.raw(n * size)
                return f"<array {n}>" if n > 64 else list(struct.unpack(f"<{n}{fmt}", data))
            vals = [self.value(et) for _ in range(n)]
            return f"<array {n}>" if n > 64 else vals
        fmt, size = META[t]
        return struct.unpack("<" + fmt, self.raw(size))[0]


def parse_gguf(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF":
            sys.exit("not a GGUF file")
        version, n_t, n_kv = r.u32(), r.u64(), r.u64()
        meta = {}
        for _ in range(n_kv):
            k = r.str()
            meta.setdefault(k, r.value(r.u32()))
        tensors = []
        for _ in range(n_t):
            name = r.str()
            dims = [r.u64() for _ in range(r.u32())]
            t, off = r.u32(), r.u64()
            tensors.append((name, dims, t, off))
        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    return version, meta, tensors, data_start


def category(name):
    if name.startswith("output_hc_"):
        return "hc_head_" + name[len("output_hc_"):].split(".")[0]
    base = re.sub(r"^blk\.\d+\.", "", name).replace(".weight", "")
    return {
        "hc_attn_down_inject": "hc_attn_down",
        "hc_ffn_down_inject": "hc_ffn_down",
        "hc_attn_up": "hc_attn_up",
        "hc_ffn_up": "hc_ffn_up",
        "indexer.k_proj": "indexer_k",
        "indexer.q_proj": "indexer_q",
        "ssm_beta_alpha": "eta_alpha(ssm_beta_alpha)",
        "ple_conv1d": "ple_conv1d",
    }.get(base, base)


def layer_of(name):
    m = re.match(r"^blk\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


# --------------------------------------------------------------- planes
T_EHI = bytes(((x & 0x7F) << 1) for x in range(256))  # from high byte
T_ELO = bytes((x >> 7) for x in range(256))           # from low byte
T_SHI = bytes((x & 0x80) for x in range(256))
T_SLO = bytes((x & 0x7F) for x in range(256))
T_RHI_E = bytes((x >> 1) for x in range(256))         # exp -> high byte bits
T_RLO_E = bytes(((x & 1) << 7) for x in range(256))   # exp -> low byte bit 7


def bor(a, b):
    """Element-wise OR of two equal-length byte strings (big-int trick)."""
    n = len(a)
    return (int.from_bytes(a, "little") | int.from_bytes(b, "little")).to_bytes(n, "little")


def split_planes(raw):
    lo, hi = raw[0::2], raw[1::2]
    exp = bor(hi.translate(T_EHI), lo.translate(T_ELO))
    sm = bor(hi.translate(T_SHI), lo.translate(T_SLO))
    return exp, sm


def join_planes(exp, sm):
    hi = bor(sm.translate(T_SHI), exp.translate(T_RHI_E))
    lo = bor(sm.translate(T_SLO), exp.translate(T_RLO_E))
    out = bytearray(2 * len(exp))
    out[0::2] = lo
    out[1::2] = hi
    return bytes(out)


# ------------------------------------------------------------ statistics
def entropy(hist):
    n = sum(hist)
    return -sum(c / n * math.log2(c / n) for c in hist if c) if n else 0.0


def huffman_lengths(hist):
    syms = [(c, s) for s, c in enumerate(hist) if c]
    if len(syms) == 1:
        return {syms[0][1]: 1}
    heap = [(c, i, (s,)) for i, (c, s) in enumerate(syms)]
    heapq.heapify(heap)
    depth = Counter()
    uid = len(heap)
    while len(heap) > 1:
        c1, _, a = heapq.heappop(heap)
        c2, _, b = heapq.heappop(heap)
        for s in a + b:
            depth[s] += 1
        heapq.heappush(heap, (c1 + c2, uid, a + b))
        uid += 1
    return dict(depth)


def limited_lengths(hist, L):
    """Optimal length-limited prefix code (package-merge)."""
    syms = sorted((c, s) for s, c in enumerate(hist) if c)
    if len(syms) == 1:
        return {syms[0][1]: 1}
    if (1 << L) < len(syms):
        raise ValueError("L too small")
    leaves = [(c, (s,)) for c, s in syms]
    prev = list(leaves)
    for _ in range(L - 1):
        pk = [(prev[i][0] + prev[i + 1][0], prev[i][1] + prev[i + 1][1])
              for i in range(0, len(prev) - 1, 2)]
        prev = sorted(leaves + pk, key=lambda x: x[0])
    lens = Counter()
    for _, ss in prev[: 2 * len(syms) - 2]:
        for s in ss:
            lens[s] += 1
    return dict(lens)


def canonical(lens):
    """symbol -> (code, length), canonical ordering by (length, symbol)."""
    code, prev_len, out = 0, 0, {}
    for s in sorted(lens, key=lambda s: (lens[s], s)):
        code <<= lens[s] - prev_len
        out[s] = (code, lens[s])
        prev_len = lens[s]
        code += 1
    return out


def code_bits(hist, lens, fallback=None):
    """Total exponent bits for hist under length table; symbols missing from
    lens cost `fallback` (None -> error)."""
    tot = 0
    for s, c in enumerate(hist):
        if c:
            if s in lens:
                tot += c * lens[s]
            elif fallback is None:
                raise KeyError(s)
            else:
                tot += c * fallback
    return tot


def topk(hist, k):
    return [s for s, c in sorted(enumerate(hist), key=lambda x: (-x[1], x[0]))[:k] if c]


def escape_bits(hist, dictionary, nbits):
    d = set(dictionary)
    esc = sum(c for s, c in enumerate(hist) if c and s not in d)
    return sum(hist) * nbits + esc * 8, esc


PATCH_BITS = 24  # per exception: 16-bit in-chunk index + 8-bit raw exponent


def window(hist, nb, base=None):
    """Fixed nb-bit offset (exp - base) for exponents in [base, base+2^nb);
    others go to a patch list.  Returns (base, exceptions)."""
    w = 1 << nb
    if base is None:
        base = max(range(256 - w + 1), key=lambda b: sum(hist[b:b + w]))
    return base, sum(hist) - sum(hist[base:base + w])


FOR_HDR = 8 + 4  # min exponent + width


def block_for(exp, B):
    """Width histogram for frame-of-reference blocks of B exponents."""
    widths = Counter()
    n = len(exp)
    full = n - n % B
    for i in range(0, full, B):
        blk = exp[i:i + B]
        widths[(max(blk) - min(blk)).bit_length()] += 1
    if full != n:
        blk = exp[full:]
        widths[(max(blk) - min(blk)).bit_length()] += 1
    return widths


def for_bits(widths, n, B):
    # payload bits: every block pays header + B*k (tail block pays its own size;
    # we count it as a full block -> slight over-estimate, <= 1 block/tensor)
    return sum(cnt * (FOR_HDR + B * k) for k, cnt in widths.items())


# -------------------------------------------------------------- codecs
class BitWriter:
    def __init__(self):
        self.parts = []
        self.nbits = 0

    def put(self, code, length):
        self.parts.append(format(code, f"0{length}b") if length else "")
        self.nbits += length

    def getvalue(self):
        return "".join(self.parts)


def enc_prefix(exp, table):
    """table: sym -> (code, len). Returns bitstring."""
    lut = [format(table[s][0], f"0{table[s][1]}b") if s in table else None for s in range(256)]
    return "".join(lut[e] for e in exp)


def dec_prefix(bits, table, n):
    maxlen = max(l for _, l in table.values())
    lut = [None] * (1 << maxlen)
    for s, (c, l) in table.items():
        base = c << (maxlen - l)
        for j in range(1 << (maxlen - l)):
            lut[base + j] = (s, l)
    bits += "0" * maxlen
    out = bytearray(n)
    pos = 0
    for i in range(n):
        s, l = lut[int(bits[pos:pos + maxlen], 2)]
        out[i] = s
        pos += l
    return bytes(out), pos


def enc_escape(exp, dictionary, nbits):
    esc_code = len(dictionary)  # index K == escape
    lut = [None] * 256
    for i, s in enumerate(dictionary):
        lut[s] = format(i, f"0{nbits}b")
    esc = format(esc_code, f"0{nbits}b")
    for s in range(256):
        if lut[s] is None:
            lut[s] = esc + format(s, "08b")
    return "".join(lut[e] for e in exp)


def dec_escape(bits, dictionary, nbits, n):
    K = len(dictionary)
    out = bytearray(n)
    pos = 0
    for i in range(n):
        c = int(bits[pos:pos + nbits], 2)
        pos += nbits
        if c == K:
            out[i] = int(bits[pos:pos + 8], 2)
            pos += 8
        else:
            out[i] = dictionary[c]
    return bytes(out), pos


def enc_for(exp, B):
    w = BitWriter()
    for i in range(0, len(exp), B):
        blk = exp[i:i + B]
        mn = min(blk)
        k = (max(blk) - mn).bit_length()
        w.put(mn, 8)
        w.put(k, 4)
        for e in blk:
            w.put(e - mn, k)
    return w.getvalue()


def dec_for(bits, B, n):
    out = bytearray(n)
    pos = 0
    for i in range(0, n, B):
        mn = int(bits[pos:pos + 8], 2)
        k = int(bits[pos + 8:pos + 12], 2)
        pos += 12
        for j in range(i, min(i + B, n)):
            out[j] = mn + (int(bits[pos:pos + k], 2) if k else 0)
            pos += k
    return bytes(out), pos


# ---------------------------------------------------------------- main
ESC_K = ((2, 3), (3, 7), (4, 15), (5, 31))
HUF_L = (8, 10, 12)
BLOCKS = (32, 64)


def scan_tensor(job):
    path, data_start, name, dims, off = job
    ne = 1
    for x in dims:
        ne *= x
    with open(path, "rb") as f:
        f.seek(data_start + off)
        raw = f.read(ne * 2)
    assert len(raw) == ne * 2
    h16 = Counter(memoryview(raw).cast("H"))
    eh, sh = [0] * 256, [0] * 256
    zeros = h16.get(0, 0) + h16.get(0x8000, 0)
    sub = 0
    for v, c in h16.items():
        e = (v >> 7) & 0xFF
        eh[e] += c
        sh[((v >> 8) & 0x80) | (v & 0x7F)] += c
        if e == 0 and (v & 0x7F):
            sub += c
        if e == 0xFF:
            raise ValueError(f"inf/nan in {name}")
    exp, _ = split_planes(raw)
    fw = {B: block_for(exp, B) for B in BLOCKS}
    return dict(name=name, cat=category(name), layer=layer_of(name), dims=dims,
                n=ne, bytes=ne * 2, zeros=zeros, sub=sub, eh=eh, sh=sh, fw=fw)


def analyze(path, rt_elems, jobs_n):
    t0 = time.time()
    version, meta, tensors, data_start = parse_gguf(path)
    bf = [(n, d, o) for n, d, t, o in tensors if t == BF16]
    jobs = [(path, data_start, name, dims, off) for name, dims, off in bf]
    with mp.Pool(min(jobs_n, len(jobs))) as pool:
        per = pool.map(scan_tensor, jobs, chunksize=1)
    t_scan = time.time() - t0

    # global LUTs (one table for the whole model, from the all-BF16 histogram)
    g_eh = [sum(p["eh"][s] for p in per) for s in range(256)]
    g_huf = huffman_lengths(g_eh)
    g_lim = {L: limited_lengths(g_eh, L) for L in HUF_L}
    g_dict = {nb: topk(g_eh, k) for nb, k in ESC_K}
    g_win = {nb: window(g_eh, nb)[0] for nb in (3, 4)}

    def metrics(eh, n, fw):
        """exponent bits per element for each scheme."""
        m = {"H": entropy(eh)}
        lens = huffman_lengths(eh)
        m["huf_t"] = code_bits(eh, lens) / n
        m["huf_t_maxlen"] = max(lens.values())
        m["huf_g"] = code_bits(eh, g_huf) / n
        for L in HUF_L:
            m[f"hufL{L}_t"] = code_bits(eh, limited_lengths(eh, L)) / n
            m[f"hufL{L}_g"] = code_bits(eh, g_lim[L]) / n
        for nb, k in ESC_K:
            m[f"esc{nb}_t"] = escape_bits(eh, topk(eh, k), nb)[0] / n
            bits, esc = escape_bits(eh, g_dict[nb], nb)
            m[f"esc{nb}_g"] = bits / n
            m[f"esc{nb}_g_rate"] = esc / n
        for B in BLOCKS:
            m[f"for{B}"] = for_bits(fw[B], n, B) / n
        for nb in (3, 4):
            _, exc = window(eh, nb, g_win[nb])
            m[f"win{nb}_g"] = nb + exc * PATCH_BITS / n
            m[f"win{nb}_g_rate"] = exc / n
        return m

    for p in per:
        p["m"] = metrics(p["eh"], p["n"], p["fw"])

    groups = defaultdict(list)
    for p in per:
        groups[p["cat"]].append(p)
        if p["cat"].startswith("hc_") and not p["cat"].startswith("hc_head"):
            groups["hc_* (40 layers x 4)"].append(p)
        if p["cat"].startswith("hc_"):
            groups["hc_* + hc_head"].append(p)
        groups["ALL BF16"].append(p)

    agg = {}
    for g, ps in groups.items():
        n = sum(p["n"] for p in ps)
        eh = [sum(p["eh"][s] for p in ps) for s in range(256)]
        sh = [sum(p["sh"][s] for p in ps) for s in range(256)]
        fw = {B: sum((p["fw"][B] for p in ps), Counter()) for B in BLOCKS}
        m = metrics(eh, n, fw)
        # sum of per-tensor-LUT costs (what a per-tensor table actually achieves)
        for key in ["huf_t"] + [f"hufL{L}_t" for L in HUF_L] + [f"esc{nb}_t" for nb, _ in ESC_K]:
            m[key + "_sum"] = sum(p["m"][key] * p["n"] for p in ps) / n
        m["Hsm"] = entropy(sh)
        m["H_cond_sum"] = sum(p["m"]["H"] * p["n"] for p in ps) / n
        nz = sum(1 for c in eh if c)
        agg[g] = dict(tensors=len(ps), n=n, bytes=2 * n,
                      zeros=sum(p["zeros"] for p in ps), sub=sum(p["sub"] for p in ps),
                      eh=eh, distinct=nz, emin=min(s for s in range(256) if eh[s]),
                      emax=max(s for s in range(256) if eh[s]), fw={B: dict(fw[B]) for B in BLOCKS},
                      m=m)

    # ---- round trip
    rt = []
    with open(path, "rb") as f:
        for want in ("blk.0.hc_attn_down_inject.weight", "blk.0.hc_ffn_up.weight"):
            name, dims, off = next(x for x in bf if x[0] == want)
            ne = 1
            for x in dims:
                ne *= x
            n = ne if rt_elems <= 0 else min(ne, rt_elems)
            f.seek(data_start + off)
            raw = f.read(2 * n)
            exp, sm = split_planes(raw)
            assert join_planes(exp, sm) == raw, "plane split not invertible"
            eh = [0] * 256
            for e, c in Counter(exp).items():
                eh[e] = c
            res = {"tensor": name, "elems": n}
            cases = []
            tab = canonical(g_lim[12])
            cases.append(("hufL12_global", lambda: enc_prefix(exp, tab),
                          lambda b: dec_prefix(b, tab, n), code_bits(eh, g_lim[12])))
            tab_t = canonical(huffman_lengths(eh))
            cases.append(("huf_unlimited_tensor", lambda: enc_prefix(exp, tab_t),
                          lambda b: dec_prefix(b, tab_t, n), code_bits(eh, huffman_lengths(eh))))
            for nb, k in ESC_K:
                d = g_dict[nb]
                cases.append((f"esc{nb}b_top{k}_global",
                              (lambda d=d, nb=nb: enc_escape(exp, d, nb)),
                              (lambda b, d=d, nb=nb: dec_escape(b, d, nb, n)),
                              escape_bits(eh, d, nb)[0]))
            for B in BLOCKS:
                cases.append((f"for{B}", (lambda B=B: enc_for(exp, B)),
                              (lambda b, B=B: dec_for(b, B, n)),
                              for_bits(block_for(exp, B), n, B) if n % B == 0 else None))
            for label, enc, dec, predicted in cases:
                t1 = time.time()
                bits = enc()
                dexp, used = dec(bits)
                ok = join_planes(dexp, sm) == raw and used == len(bits)
                res[label] = dict(bits=len(bits), predicted=predicted,
                                  bits_match=(predicted is None or predicted == len(bits)),
                                  bit_exact=ok, sec=round(time.time() - t1, 2))
                if not ok:
                    raise SystemExit(f"ROUND TRIP FAILED: {name} {label}")
            rt.append(res)

    return dict(path=path, version=version, data_start=data_start,
                n_tensors=len(tensors), n_bf16=len(bf), scan_sec=round(t_scan, 2),
                total_sec=round(time.time() - t0, 2),
                g_dict={nb: g_dict[nb] for nb in g_dict}, g_win=g_win,
                g_huf_maxlen=max(g_huf.values()),
                per=[{k: v for k, v in p.items() if k not in ("sh", "fw")} | {"fw": {B: dict(p["fw"][B]) for B in BLOCKS}} for p in per],
                agg=agg, roundtrip=rt)


# --------------------------------------------------------------- report
def fmt_ratio(eb):
    return (8 + eb) / 16


def print_report(R):
    A = R["agg"]
    order = ["hc_attn_down", "hc_attn_up", "hc_ffn_down", "hc_ffn_up",
             "hc_* (40 layers x 4)", "hc_head_down", "hc_head_up", "hc_* + hc_head",
             "indexer_k", "indexer_q", "eta_alpha(ssm_beta_alpha)", "ple_conv1d", "ALL BF16"]
    order = [g for g in order if g in A]
    p = print
    p(f"file: {R['path']}  GGUF v{R['version']}  tensors={R['n_tensors']}  BF16 tensors={R['n_bf16']}")
    p(f"data_start={R['data_start']}  scan={R['scan_sec']} s  total(incl. round trip)={R['total_sec']} s\n")

    p("### Inventory and exponent entropy\n")
    p("| Category | Tensors | Bytes | MiB | Elements | Zeros | Subnormal | Distinct exp | Exp range | H(exp) b | H(s+m) b | (8+H)/16 |")
    p("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for g in order:
        a, m = A[g], A[g]["m"]
        p(f"| {g} | {a['tensors']} | {a['bytes']:,} | {a['bytes']/2**20:.2f} | {a['n']:,} | "
          f"{a['zeros']/a['n']*100:.4f}% | {a['sub']/a['n']*100:.4f}% | {a['distinct']} | "
          f"{a['emin']}..{a['emax']} | {m['H']:.4f} | {m['Hsm']:.4f} | {fmt_ratio(m['H']):.4f} |")

    p("\n### Exponent bits/element by scheme (sign+mantissa plane always 8 b raw)\n")
    hdr = ["H", "huf_g", "hufL12_g", "hufL10_g", "hufL8_g", "huf_t_sum", "esc2_g", "esc3_g", "esc4_g",
           "esc5_g", "esc4_t_sum", "for32", "for64", "win3_g", "win4_g"]
    p("| Category | " + " | ".join(hdr) + " |")
    p("|---|" + "---:|" * len(hdr))
    for g in order:
        m = A[g]["m"]
        p(f"| {g} | " + " | ".join(f"{m[k]:.4f}" for k in hdr) + " |")

    p("\n### Total BF16 size ratio = (8 + exp bits) / 16 and savings\n")
    sch = [("H (bound)", "H"), ("Huffman global", "huf_g"), ("Huffman L<=12 global", "hufL12_g"),
           ("Huffman L<=8 global", "hufL8_g"), ("top-3/2b+esc", "esc2_g"), ("top-7/3b+esc", "esc3_g"),
           ("top-15/4b+esc", "esc4_g"), ("top-31/5b+esc", "esc5_g"), ("FOR-32", "for32"), ("FOR-64", "for64"),
           ("win4+patch", "win4_g")]
    p("| Category | " + " | ".join(s for s, _ in sch) + " |")
    p("|---|" + "---:|" * len(sch))
    for g in order:
        m = A[g]["m"]
        p(f"| {g} | " + " | ".join(f"{fmt_ratio(m[k]):.4f} ({(1-fmt_ratio(m[k]))*100:.1f}%)" for _, k in sch) + " |")

    p("\n### Compressed bytes (exp coded + 8 b s+m raw)\n")
    p("| Category | Raw bytes | Huffman global | Huffman L<=12 global | top-15/4b+esc | top-7/3b+esc | FOR-32 | win4+patch |")
    p("|---|---:|---:|---:|---:|---:|---:|---:|")
    for g in order:
        a, m = A[g], A[g]["m"]
        cb = lambda k: math.ceil(a["n"] * (8 + m[k]) / 8)
        p(f"| {g} | {a['bytes']:,} | {cb('huf_g'):,} | {cb('hufL12_g'):,} | {cb('esc4_g'):,} | {cb('esc3_g'):,} | {cb('for32'):,} | {cb('win4_g'):,} |")

    p("\n### Escape rates with the global dictionary\n")
    p("| Category | top-3 esc | top-7 esc | top-15 esc | top-31 esc | win3 patch | win4 patch |")
    p("|---|---:|---:|---:|---:|---:|---:|")
    for g in order:
        m = A[g]["m"]
        p(f"| {g} | " + " | ".join(f"{m[f'esc{nb}_g_rate']*100:.3f}%" for nb, _ in ESC_K) +
          f" | {m['win3_g_rate']*100:.3f}% | {m['win4_g_rate']*100:.3f}% |")
    p(f"\nGlobal windows (base exponent): {R['g_win']}  (patch cost {PATCH_BITS} b/exception)")

    p("\nGlobal dictionaries (exponent values, most frequent first):")
    for nb, d in R["g_dict"].items():
        p(f"  {nb}-bit: {d}")
    p(f"Global unlimited Huffman max codeword length: {R['g_huf_maxlen']}")
    p("Per-category unlimited per-category-Huffman max length: " +
      ", ".join(f"{g}={A[g]['m']['huf_t_maxlen']}" for g in order))

    p("\n### FOR block width distribution (fraction of blocks with width k)\n")
    for g in ("hc_* (40 layers x 4)", "ALL BF16"):
        for B in BLOCKS:
            fw = A[g]["fw"][B]
            tot = sum(fw.values())
            p(f"  {g} B={B}: " + ", ".join(f"k={k}:{fw[k]/tot*100:.2f}%" for k in sorted(fw)))

    p("\n### Per-layer spread (40 layers): min / median / max\n")
    p("| Category | H(exp) | Huffman per-tensor | Huffman global | top-15/4b global | top-15/4b per-tensor | top-7/3b global | FOR-32 | win4+patch global |")
    p("|---|---|---|---|---|---|---|---|---|")
    keys = ["H", "huf_t", "huf_g", "esc4_g", "esc4_t", "esc3_g", "for32", "win4_g"]
    bycat = defaultdict(list)
    for t in R["per"]:
        bycat[t["cat"]].append(t)
    for g in order:
        ts = bycat.get(g)
        if not ts or len(ts) < 2:
            continue
        cells = []
        for k in keys:
            v = sorted(t["m"][k] for t in ts)
            med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
            cells.append(f"{v[0]:.3f} / {med:.3f} / {v[-1]:.3f}")
        p(f"| {g} ({len(ts)}) | " + " | ".join(cells) + " |")

    p("\nGlobal-LUT penalty vs per-category-sum per-tensor LUT (exp bits/elem):")
    for g in order:
        m = A[g]["m"]
        p(f"  {g}: huffman global {m['huf_g']:.4f} vs per-tensor {m['huf_t_sum']:.4f}; "
          f"top-15 global {m['esc4_g']:.4f} vs per-tensor {m['esc4_t_sum']:.4f}")

    p("\n### Exponent histogram (hc_* 40x4 and ALL BF16), nonzero bins\n")
    for g in ("hc_* (40 layers x 4)", "ALL BF16"):
        eh, n = A[g]["eh"], A[g]["n"]
        p(f"  {g}: " + ", ".join(f"{s}:{eh[s]}" for s in range(256) if eh[s]))

    p("\n### Round trip (real bit-packed encode -> decode -> rebuild BF16, compare bytes)\n")
    p("| Tensor | Elements | Scheme | Exp bits | Predicted | Bits match | Bit-exact | s |")
    p("|---|---:|---|---:|---:|---|---|---:|")
    for r in R["roundtrip"]:
        for k, v in r.items():
            if isinstance(v, dict):
                p(f"| {r['tensor']} | {r['elems']:,} | {k} | {v['bits']:,} | {v['predicted']} | "
                  f"{v['bits_match']} | {v['bit_exact']} | {v['sec']} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--json")
    ap.add_argument("--rt-elems", type=int, default=0)
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    R = analyze(a.gguf, a.rt_elems, a.jobs)
    print_report(R)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(R, f, indent=1, default=str)


if __name__ == "__main__":
    main()
