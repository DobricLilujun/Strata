#!/usr/bin/env python3
"""What quantization the MoE expert tensors of a GGUF actually use.

The Strata engine on an integrated NVIDIA GPU refuses some of them
("blk.5.experts are Q4_K/Q4_K, which the native expert kernels do not take"), and this answers the
question before downloading 20 GB to find out.  Reads only the GGUF header.

  python3 tools/thor/gguf_expert_types.py <a.gguf> [<b.gguf> ...]
"""
import collections
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "BF16", 3: "Q4_0", 4: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
         9: "Q8_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
         16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
         22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
         28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "TQ1_0", 33: "TQ2_0"}

FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q",
       11: "<q", 12: "<d"}


def rstring(f):
    n = struct.unpack("<Q", f.read(8))[0]
    if n > (1 << 26):
        raise ValueError(f"absurd string length {n}")
    return f.read(n).decode("utf-8", "replace")


def rvalue(f, ty):
    if ty == 8:
        return rstring(f)
    if ty == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == 8:                                   # a vocabulary: count it, do not print it
            for _ in range(n):
                rstring(f)
            return f"<{n} strings>"
        return [rvalue(f, et) for _ in range(n)]
    fmt = FMT.get(ty)
    if fmt is None:
        raise ValueError(f"unknown GGUF metadata type {ty}")
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def main(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            print(f"{path}: not a GGUF")
            return
        ver = struct.unpack("<I", f.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        meta = {}
        for _ in range(n_kv):
            k = rstring(f)
            meta[k] = rvalue(f, struct.unpack("<I", f.read(4))[0])
        kinds = collections.defaultdict(collections.Counter)
        for _ in range(n_tensors):
            name = rstring(f)
            nd = struct.unpack("<I", f.read(4))[0]
            f.read(8 * nd)
            ty = struct.unpack("<I", f.read(4))[0]
            f.read(8)
            kind = "other"
            for part in ("ffn_gate_exps", "ffn_down_exps", "ffn_up_exps", ".experts",
                         "ffn_gate", "ffn_down", "ffn_up", "attn_q", "attn_k", "attn_v", "attn_out"):
                if part in name:
                    kind = part.lstrip(".")
                    break
            kinds[kind][TYPES.get(ty, str(ty))] += 1
    print(path)
    print(f"  GGUF v{ver}, {n_tensors} tensors")
    arch = next((k for k in meta if k.endswith(".expert_count")), None)
    fam = arch.split(".")[0] if arch else "?"
    for k in (f"{fam}.nextn_predict_layers", f"{fam}.expert_count", f"{fam}.expert_used",
              "general.file_type", "tokenizer.ggml.pre", "general.name"):
        if k in meta:
            print(f"  {k} = {meta[k]}")
    for kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "experts",
                 "attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_down", "other"):
        if kinds.get(kind):
            print(f"  {kind:15s} {dict(kinds[kind])}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            main(p)
        except Exception as e:
            print(f"{p}: {e!r}")
