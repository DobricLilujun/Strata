#!/usr/bin/env python3
"""One engine, one measurement: prefill speed, time to first token, and decode speed at three
lengths.  Used to find the fastest Hy4-Flash / Qwen configuration on a Jetson AGX Thor.

  python3 tools/thor/bench_one.py --url http://127.0.0.1:8084 --model hy4-flash-sq-64 --label C1
"""
import argparse
import json
import statistics
import time
import urllib.error
import urllib.request

FILLER = ("The ring buffer keeps a fixed array and two cursors; push overwrites the oldest slot when "
          "full, pop returns the oldest item, and the size never exceeds capacity. Unit tests cover "
          "wrap-around, overwrite order, empty pop and growth beyond capacity. ")


def req(url, model, prompt, maxtok, stream=False):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": maxtok, "temperature": 0}).encode()
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(url, data=body,
                            headers={"content-type": "application/json"}), timeout=3600) as r:
        raw = r.read()
    dt = time.time() - t0
    d = json.loads(raw.decode())
    u = d.get("usage") or {}
    return u.get("prompt_tokens", 0), u.get("completion_tokens", 0), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--chars", type=int, default=40000)         # the long-prompt case (~10k tokens)
    a = ap.parse_args()
    url = a.url.rstrip("/") + "/v1/chat/completions"
    out = {}

    # warm (page cache, drafter graphs); a failure here must not sink the run
    try:
        req(url, a.model, "Say OK.", 32)
    except Exception as e:
        print("  warm-up failed:", repr(e)[:120])

    rows = []
    for name, prompt, maxtok in (("decode short", "Give me a short list of three facts about Jupiter.", 128),
                                 ("decode long", "List 30 numbered facts about the ocean, one line each.", 512),
                                 ("prefill 8k", FILLER[:9000] + "\n\nSummarize in 5 bullets.", 200),
                                 ("prefill 16k", FILLER * (a.chars // len(FILLER)) + "\n\nSummarize in 5 bullets.", 200)):
        try:
            pt, ct, dt = req(url, a.model, prompt, maxtok)
        except urllib.error.HTTPError as e:
            # a 400 here is the server saying the prompt does not fit the configured context
            body = ""
            try:
                body = e.read().decode()[:120]
            except Exception:
                pass
            print(f"  {name:12s} skipped: HTTP {e.code} {body}")
            out[name] = None
            continue
        rows.append((name, pt, ct, dt))
        print(f"  {name:12s} prompt {pt:6d} tok, {ct:4d} out in {dt:7.1f} s   "
              f"{(pt+ct)/dt:8.1f} tok/s in+out")
        if ct:
            out[name] = ct / dt

    # decode speed from the engine's own line when the caller wants the pure number: measure a repeat
    d1 = []
    for _ in range(3):
        try:
            pt, ct, dt = req(url, a.model, "List 20 numbered facts about volcanoes.", 200)
            d1.append(ct / dt if dt else 0)
        except urllib.error.HTTPError as e:
            print("  decode x3 skipped: HTTP", e.code)
            break
    dec = statistics.mean(d1) if d1 else None
    print(f"  decode x3     {(dec or 0):.2f} tok/s mean "
          f"(runs: {', '.join(f'{v:.1f}' for v in d1)})")
    print(f"### {a.label}: " + json.dumps({k: (round(v, 2) if isinstance(v, (int, float)) else None)
                                           for k, v in out.items()})
          + f' decode200={(dec or 0):.2f}')


if __name__ == "__main__":
    main()
