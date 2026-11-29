#!/usr/bin/env python3
"""Long-prompt coexistence: a realistic big-context request on one engine while the other decodes.
This is the case that used to blow the pool (KV + prompt buffers + expert streaming at once).

  python3 tools/thor/longctx_test.py --chars 40000 --maxtok 300
"""
import json
import sys
import threading
import time
import urllib.request

FILLER = ("The ring buffer keeps a fixed array and two cursors; push overwrites the oldest slot when "
          "full, pop returns the oldest item, and the size never exceeds capacity. Unit tests cover "
          "wrap-around, overwrite order, empty pop, and growth beyond capacity. ")


def post(url, model, prompt, maxtok, out):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt + "\n\nSummarize the above in three bullet points."}],
                       "max_tokens": maxtok}).encode()
    t0 = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body,
                                headers={"content-type": "application/json"}), timeout=3600) as r:
            d = json.loads(r.read().decode())
        u = d.get("usage") or {}
        out.append((model, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), time.time() - t0, None))
    except Exception as e:
        out.append((model, 0, 0, time.time() - t0, repr(e)))


def show(out, label):
    for model, pt, ct, dt, err in out:
        if err:
            print(f"    {model}: FAILED after {dt:.1f} s {err}")
        else:
            print(f"    {model:28s} prompt {pt:6d} tok, {ct:4d} tok in {dt:6.1f} s = {ct/max(dt,0.001):5.2f} tok/s")
    sys.stdout.flush()


def mem():
    import subprocess
    return subprocess.run(["awk", "/^MemAvailable|^AnonPages/{printf \"%s=%dGiB \", $1, $2/1048576}", "/proc/meminfo"],
                          capture_output=True, text=True).stdout.strip()


def main():
    chars = 40000
    maxtok = 300
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--chars":
            chars = int(args[i + 1])
        elif a == "--maxtok":
            maxtok = int(args[i + 1])
    prompt = FILLER * (chars // len(FILLER) + 1)
    A = "http://127.0.0.1:8081/v1/chat/completions"
    B = "http://127.0.0.1:8084/v1/chat/completions"
    mA, mB = "qwen3.8-flash-next-iq3_s", "hy4-flash-sq-64"

    print(f"  A alone, {chars} chars of prompt:"); o = []; post(A, mA, prompt, maxtok, o); show(o, "A alone")
    print(f"  B alone, short prompt:"); o = []; post(B, mB, FILLER[:200], maxtok, o); show(o, "B alone")
    print(f"  A (big prompt) and B decoding at the same time:")
    o = []
    ts = [threading.Thread(target=post, args=(A, mA, prompt, maxtok, o)),
          threading.Thread(target=post, args=(B, mB, prompt[:2000], maxtok, o))]
    [t.start() for t in ts]; [t.join() for t in ts]; show(o, "both")
    print(f"  A (big prompt) and B (big prompt) at the same time:")
    o = []
    ts = [threading.Thread(target=post, args=(A, mA, prompt, maxtok, o)),
          threading.Thread(target=post, args=(B, mB, prompt, maxtok, o))]
    [t.start() for t in ts]; [t.join() for t in ts]; show(o, "both big")
    print("  memory: " + mem())
    n = __import__("subprocess").run(["bash", "-c", "dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY"],
                                     capture_output=True, text=True).stdout.strip()
    print(f"  NVRM OOM lines: {n}")


if __name__ == "__main__":
    main()
