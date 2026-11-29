#!/usr/bin/env python3
"""Fire N requests at each of two (or more) OpenAI endpoints at the same time and report per-request
tok/s plus the aggregate - the number that shows what coexistence actually costs.

    # two engines, both decoding at once
    python3 tools/thor/coexist_client.py --label direct \
        A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8084/hy4-flash-sq-64 --n 2

    # the same through the gate proxy (one model name per upstream, one URL)
    python3 tools/thor/coexist_client.py --label gated --gate \
        A=http://127.0.0.1:8080/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8080/hy4-flash-sq-64 --n 2
"""
import concurrent.futures as cf
import json
import statistics
import sys
import time
import urllib.request

TOPICS = {
    "A": "List 25 short numbered facts about the sea.",
    "B": "List 25 short numbered facts about Jupiter.",
}


def one(url, model, maxtok, label):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": TOPICS.get(label, "Write 25 short facts.")}],
                       "max_tokens": maxtok}).encode()
    t0 = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body,
                                headers={"content-type": "application/json"}), timeout=1800) as r:
            d = json.loads(r.read().decode())
    except Exception as e:
        return (label, 0, time.time() - t0, f"FAIL {e}")
    dt = time.time() - t0
    k = (d.get("usage") or {}).get("completion_tokens", 0)
    return (label, k, dt, None)


def main():
    targets, n, maxtok, label = [], 2, 300, "run"
    for a in sys.argv[1:]:
        if a == "--n":
            continue
        if a.startswith("--n="):
            n = int(a.split("=", 1)[1])
        elif a.startswith("--maxtok="):
            maxtok = int(a.split("=", 1)[1])
        elif a.startswith("--label="):
            label = a.split("=", 1)[1]
        elif "=" in a and a.split("=", 1)[1].startswith("http"):
            tag, rest = a.split("=", 1)
            tag, url = tag.upper(), rest.strip()
            base, model = url.rsplit("/", 1)
            targets.append((tag, base.rstrip("/") + "/v1/chat/completions", model or "auto"))
    if not targets:
        sys.exit("give TAG=http://host:port/model for each endpoint")
    jobs = [(t, u, m, t) for (t, u, m) in targets for _ in range(n)]
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        out = list(ex.map(lambda j: one(j[1], j[2], maxtok, j[3]), jobs))
    wall = time.time() - t0
    tot = 0
    print(f"  [{label}] {len(jobs)} concurrent requests, wall {wall:.1f} s")
    for tag, k, dt, err in sorted(out):
        if err:
            print(f"    {tag}: {err}")
        else:
            tot += k
            print(f"    {tag}: {k:4d} tok in {dt:6.1f} s = {k/max(dt,0.001):5.2f} tok/s")
    per = [dt for _, k, dt, e in out if not e]
    print(f"    aggregate {tot} tok / {wall:.1f} s = {tot/max(wall,1):.1f} tok/s"
          + (f", per-request latency median {statistics.median(per):.1f} s" if per else ""))


if __name__ == "__main__":
    main()
