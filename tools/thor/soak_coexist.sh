#!/usr/bin/env bash
# Coexistence soak: drive two Strata servers at the same time on one unified-memory host and
# prove that neither dies and that the NVIDIA driver never runs out of memory.
# Run ON the target host.
#
#   A_URL=http://127.0.0.1:8081 A_KEY=... B_URL=http://127.0.0.1:8082 B_KEY=... \
#     bash tools/thor/soak_coexist.sh [rounds] [concurrency]
set -uo pipefail

A_URL=${A_URL:-http://127.0.0.1:8081}
A_KEY=${A_KEY:-}
B_URL=${B_URL:-http://127.0.0.1:8082}
B_KEY=${B_KEY:-}
ROUNDS=${1:-3}
CONC=${2:-2}
SECS=${SECS:-120}

echo "A(qwen?)=$A_URL  B(hy4?)=$B_URL  rounds=$ROUNDS conc=$CONC"

before_dmesg=$(mktemp); after_dmesg=$(mktemp)
(dmesg -T 2>/dev/null || journalctl -k --no-pager -q 2>/dev/null) | tail -400 > "$before_dmesg"

python3 -u - "$A_URL" "$A_KEY" "$B_URL" "$B_KEY" "$ROUNDS" "$CONC" "$SECS" <<'PY'
import json, os, re, subprocess, sys, threading, time, urllib.request, urllib.error

a_url, a_key, b_url, b_key = sys.argv[1:5]
rounds, conc, secs = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])

def chat(base, key, prompt, maxtok=128):
    body = json.dumps({"model": "auto", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": maxtok, "temperature": 0}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=body,
                                headers={"content-type": "application/json",
                                         **({"authorization": "Bearer " + key} if key else {})})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    u = out.get("usage", {})
    n = u.get("completion_tokens") or len((out.get("choices") or [{}])[0].get("message", {}).get("content", "").split())
    return n, time.time() - t0

def health(base):
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/health", timeout=10) as r:
            return r.status, r.read()[:80].decode(errors="replace")
    except Exception as e:
        return 0, repr(e)

stop = False
samples = []
def sampler():
    while not stop:
        mem = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k in ("MemAvailable", "MemTotal"):
                mem[k] = int(v.strip().split()[0]) * 1024
        gpu = ""
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.strip().replace("\n", " | ")
        except Exception as e:
            gpu = repr(e)
        samples.append((time.time(), mem.get("MemAvailable", 0), gpu))
        time.sleep(2)

th = threading.Thread(target=sampler, daemon=True); th.start()

PROMPTS = ["Explain what a KV cache is in one short paragraph.",
           "Write a 12-line Python function that parses an ISO timestamp.",
           "List five facts about unified memory in embedded GPUs.",
           "Summarise the risks of running two LLM servers on one memory pool."]
fails, results = [], []
for r in range(rounds):
    for label, base, key in (("A", a_url, a_key), ("B", b_url, b_key)):
        for c in range(conc):
            try:
                n, dt = chat(base, key, PROMPTS[(r + c) % len(PROMPTS)])
                results.append((label, r, c, n, dt, n / dt if dt else 0))
                print(f"  [{label} r{r} c{c}] {n} tok in {dt:.1f}s = {n/dt:5.1f} tok/s")
            except Exception as e:
                fails.append((label, r, c, repr(e)))
                print(f"  [{label} r{r} c{c}] FAILED {e!r}")
    time.sleep(2)

stop = True; th.join(timeout=5)
print("\n-- health after the load --")
for label, base in (("A", a_url), ("B", b_url)):
    st, txt = health(base)
    print(f"  {label} {base} -> {st} {txt}")
print("\n-- memory during the load --")
if samples:
    lo = min(s[1] for s in samples)
    print(f"  MemAvailable: start {samples[0][1]/2**30:.1f} GiB, min {lo/2**30:.1f} GiB, end {samples[-1][1]/2**30:.1f} GiB")
    print(f"  GPU memory.used samples: {samples[0][2]}  ->  {samples[-1][2]}")
print(f"\n-- {len(results)} ok, {len(fails)} failed --")
sys.exit(1 if fails else 0)
PY
load_rc=$?

(dmesg -T 2>/dev/null || journalctl -k --no-pager -q 2>/dev/null) | tail -400 > "$after_dmesg"
echo "===== kernel / driver messages during the soak ====="
new=$(comm -13 <(sort "$before_dmesg") <(sort "$after_dmesg"))
bad=$(printf '%s\n' "$new" | grep -iE "out of memory|oom-kill|killed process|NV_ERR_NO_MEMORY|nvCheckOkFailed" || true)
if [ -n "$bad" ]; then echo "DRIVER/OOM EVENTS FOUND:"; printf '%s\n' "$bad" | tail -15; else echo "no OOM / NVRM out-of-memory events"; fi
echo "===== verdict ====="
echo "load exit code: $load_rc"
[ -z "$bad" ] && [ "$load_rc" = 0 ] && echo "PASS: both servers answered every request, no OOM in the kernel log" || echo "FAIL (see above)"
rm -f "$before_dmesg" "$after_dmesg"
