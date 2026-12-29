#!/usr/bin/env python3
"""Drive strata-dsv41 --serve through a named fifo.

The engine's stdin stays open for the whole run (a reader that sees EOF closes the
conversation), so the request end is a fifo held open r+ rather than a pipe the parent
hands a write end to.  The engine's reply stream goes to a file, and this driver tails
that file: nothing in the loop depends on stdio buffering in either direction.

Usage: ds4_serve.py --bin DIR --models DIR --out DIR [--ctx 4096,...] [--decode 128]
                    [--ssd-cache 40] [--experts 6] [--max-context 131072]
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

VOCAB_SAFE = (2000, 100000)


def wait_for(path, pattern, timeout, since=0):
    """Read `path` from byte offset `since` until a line matches `pattern`. Returns (line, offset)."""
    t0 = time.time()
    f = open(path, "r", errors="replace")
    f.seek(since)
    while time.time() - t0 < timeout:
        ln = f.readline()
        if not ln:
            if not os.path.exists(path):
                return None, since
            time.sleep(0.5)
            continue
        s = ln.strip()
        if s.startswith("ERR"):
            print("  引擎报错: " + s[:220], flush=True)
        if re.match(pattern, s):
            pos = f.tell()
            f.close()
            return s, pos
        elif s and not s.startswith(("ds4:", "INFO", "READY", "maya", "T ")):
            print("  · " + s[:200], flush=True)
    f.close()
    return None, since


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", default="4096,16384,32768,65536,131072")
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--ssd-cache", default="40")
    ap.add_argument("--experts", default="6")
    ap.add_argument("--max-context", type=int, default=131072)
    ap.add_argument("--load-timeout", type=int, default=1800)
    ap.add_argument("--req-timeout", type=int, default=14400)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    fifo = os.path.join(a.out, "in.fifo")
    if os.path.exists(fifo):
        os.unlink(fifo)
    os.mkfifo(fifo)
    log = os.path.join(a.out, "serve.log")

    model = os.path.join(a.models, "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf")
    engram = os.path.join(a.models, "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf")
    cmd = [os.path.join(a.bin, "strata-dsv41"), "--model", model, "--engram", engram,
           "--max-context", str(a.max_context), "--mmap-experts", "on",
           "--ssd-cache", str(a.ssd_cache), "--experts", str(a.experts), "--serve"]
    env = dict(os.environ, STRATA_DS4_REUSE="0")     # every prompt reads its whole prompt: no borrowed state
    print(" ".join(cmd), flush=True)

    # O_RDWR on a fifo: opens without waiting for a writer, never gives the child EOF, and stays
    # the request end for the whole run.  A raw fd, because a buffered r+ file object insists on seeking.
    req = os.open(fifo, os.O_RDWR)
    logf = open(log, "w")
    p = subprocess.Popen(cmd, stdin=req, stdout=logf, stderr=subprocess.STDOUT, env=env)

    line, off = wait_for(log, r"^READY", a.load_timeout)
    if not line:
        print("引擎没能 READY（见 %s）" % log, flush=True)
        p.kill()
        return 1
    print("  " + line, flush=True)
    ctx_info = re.search(r"context=(\d+) kv=(\S+) kv_resident=(\d+).*expert_slots=(\d+).*cpu_experts=(\d+)",
                         open(log).read())
    info = ctx_info.groupdict() if ctx_info else {}
    print("  布局: " + json.dumps(info), flush=True)

    rng = random.Random(999)
    rows = []
    for c in [int(x) for x in a.ctx.split(",")]:
        plen = c - a.decode - 64          # room for the generation inside the window being measured
        ids = ",".join(str(rng.randint(*VOCAB_SAFE)) for _ in range(plen))
        t0 = time.time()
        os.write(req, ("GEN %d %s\n" % (a.decode, ids)).encode())
        print("  ctx-%d: 发送 %d tokens 提示 + %d 生成 …" % (c, plen, a.decode), flush=True)
        done, off = wait_for(log, r"^DONE", a.req_timeout, since=off)
        dt = time.time() - t0
        if not done:
            print("  ctx-%d: 没有 DONE（%.0f s）" % (c, dt), flush=True)
            rows.append({"context": c, "error": "no DONE within %.0f s" % dt, "wall_s": round(dt, 1)})
            json.dump({"info": info, "rows": rows}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
            continue
        f = done.split()          # DONE <generated> <prompt> <prompt ms> <decode ms> <stop|length|cancel> 0 0 <reused> 0 0
        gen, prompt, pms, dns = int(f[1]), int(f[2]), float(f[3]), float(f[4])
        row = {"context": c, "requested_prompt": plen, "prompt_tokens": prompt, "generated": gen,
               "prompt_ms": pms, "decode_ms": dns,
               "prefill_tok_s": round(1000.0 * prompt / pms, 1) if pms > 0 else None,
               "decode_tok_s": round(1000.0 * gen / dns, 1) if dns > 0 else None,
               "stop": f[5], "reused": int(f[9]) if len(f) > 9 else None, "wall_s": round(dt, 1)}
        rows.append(row)
        print("  ctx-%-7d prompt %7d  prefill %7.1f tok/s  decode %6.1f tok/s   (prompt %.0f s, decode %.0f s)"
              % (c, prompt, row["prefill_tok_s"] or 0, row["decode_tok_s"] or 0, pms / 1000.0, dns / 1000.0), flush=True)
        json.dump({"info": info, "rows": rows}, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    try:
        os.write(req, b"QUIT\n")
    except OSError:
        pass
    os.close(req)
    try:
        p.wait(timeout=180)
    except subprocess.TimeoutExpired:
        p.kill()
    logf.close()
    print("完成: %s" % os.path.join(a.out, "results.json"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
