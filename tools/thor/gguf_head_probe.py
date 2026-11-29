#!/usr/bin/env python3
"""Ask a Hugging Face GGUF, over an HTTP Range request, what its MoE expert tensors are - without
downloading the file.  Strata's engine on an integrated NVIDIA GPU refuses some expert quantizations
("blk.N.experts are Q3_K/Q5_K, which the native expert kernels do not take"), so this is how you pick
the right file before spending 20 GB and 10 minutes on it.

  python3 tools/thor/gguf_head_probe.py <repo-id> <file-name> [...]
"""
import collections
import json
import struct
import sys
import urllib.request

TYPES = {3: "Q4_0", 4: "Q4_1", 6: "Q5_0", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
         13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
         22: "IQ3_XS", 23: "IQ3_XXS", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 30: "IQ4_XS"}


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                               "User-Agent": "strata-thor-tools/1.0"})
    r = urllib.request.urlopen(req, timeout=90)
    return r.read(end - start + 1)


class Reader:
    def __init__(self, data):
        self.d, self.i = data, 0

    def take(self, n):
        if self.i + n > len(self.d):
            raise EOFError("header slice too small")
        b = self.d[self.i:self.i + n]
        self.i += n
        return b

    def string(self):
        n = struct.unpack("<Q", self.take(8))[0]
        if n > (1 << 24):
            raise ValueError(f"absurd string length {n}")
        return self.take(n).decode("utf-8", "replace")

    def value(self, ty):
        if ty == 8:
            return self.string()
        if ty == 9:
            et = struct.unpack("<I", self.take(4))[0]
            n = struct.unpack("<Q", self.take(8))[0]
            if et == 8:
                for _ in range(n):
                    self.string()
                return f"<{n} strings>"
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
                   10: "<Q", 11: "<q", 12: "<d"}.get(et)
            if fmt:                                   # a numeric array: skip it whole, do not stop early
                raw = self.take(n * struct.calcsize(fmt))
                step = struct.calcsize(fmt)
                return [struct.unpack(fmt, raw[k * step:(k + 1) * step])[0] for k in range(min(n, 64))] + \
                       (["..."] if n > 64 else [])
            return [self.value(et) for _ in range(n)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
               10: "<Q", 11: "<q", 12: "<d"}[ty]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]


def probe(repo, name):
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    win = int(__import__("os").environ.get("GGUF_HEAD_WINDOW", 80_000_000))
    head = get(url, 0, win - 1)                    # the tokenizer table alone is tens of MB
    if head[:4] != b"GGUF":
        print(f"{repo} :: {name}: not a GGUF ({head[:40]!r})")
        return
    r = Reader(head)
    r.take(4)
    ver = struct.unpack("<I", r.take(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", r.take(16))
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        meta[k] = r.value(struct.unpack("<I", r.take(4))[0])
    kinds = collections.defaultdict(collections.Counter)
    per_layer = {}
    try:
        for _ in range(n_tensors):
            nm = r.string()
            nd = struct.unpack("<I", r.take(4))[0]
            dims = [struct.unpack("<Q", r.take(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", r.take(4))[0]
            r.take(8)
            for part in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", ".experts", "ffn_gate", "ffn_down"):
                if part in nm:
                    kinds[part.lstrip(".")][TYPES.get(ty, str(ty))] += 1
                    blk = nm.split(".")[1] if nm.startswith("blk.") else "?"
                    per_layer.setdefault(blk, {})[part.lstrip(".")] = TYPES.get(ty, str(ty))
                    break
    except EOFError:
        print("  (tensor list cut off by the window; what was read is still shown)")
    fam = next((k.split(".")[0] for k in meta if k.endswith(".expert_count")), "?")
    print(f"{repo} :: {name}")
    print(f"  arch={fam} tensors={n_tensors} nextn={meta.get(fam + '.nextn_predict_layers', 'NONE')}"
          f" experts={meta.get(fam + '.expert_count')}")
    for k in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "experts"):
        if kinds.get(k):
            print(f"  {k:15s} {dict(kinds[k])}")
    for blk in list(per_layer)[:2] + ["5"]:
        if blk in per_layer:
            print(f"  blk.{blk}: {per_layer[blk]}")


if __name__ == "__main__":
    jobs = []
    args = sys.argv[1:]
    for a in args:
        repo, name = a.split("::", 1) if "::" in a else (a, None)
        if name is None:
            tree = json.loads(urllib.request.urlopen(
                f"https://huggingface.co/api/models/{repo}/tree/main", timeout=60).read())
            for e in tree:
                if e["path"].endswith(".gguf") and "mmproj" not in e["path"]:
                    jobs.append((repo, e["path"]))
        else:
            jobs.append((repo, name))
    for repo, name in jobs[:12]:
        try:
            probe(repo, name)
        except Exception as e:
            print(f"{repo} :: {name}: {e!r}")
