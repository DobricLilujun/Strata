#!/usr/bin/env bash
# Final configuration run on the Thor: both serves at realistic sizes, then a mixed soak.
set -u
W=~/strata-thor-work
PY=~/Strata/.venv/bin/python
SQ64=~/.local/share/strata/Strata-data/models/hy4-flash-sq-64/Hy4-Flash-SQ-64.strata
TERM=~/strata-thor-work/term0222

snap() { printf 'free=%s avail=%s cached=%s anon=%s GiB\n' \
  "$(awk '/^MemFree/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^AnonPages/{print int($2/1048576)}' /proc/meminfo)"; }
wait_health() { for i in $(seq 1 ${2:-60}); do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$1/health)" = 200 ] && { echo "  :$1 ready (~$((i*10))s)"; return 0; }; sleep 10; done; echo "  :$1 NOT ready"; return 1; }

# stop whatever we started before (own processes only)
pkill -f "serve.server.*8081"; pkill -f "serve.server.*8084"; sleep 6
echo "### baseline"; snap

python3 - <<PY
import json
f = "$W/cfgA.json"; d = json.load(open(f))
args = list(d["args"])
if "--max-context" in args:
    args[args.index("--max-context") + 1] = "32768"
else:
    args += ["--max-context", "32768"]
d["args"] = args
json.dump(d, open(f, "w"), indent=1)
g = json.load(open("$W/cfgB.json"))
g["args"] = ["--native", "$SQ64", "--no-engram", "--max-context", "16384", "--chunk", "1024",
             "--draft", "dfly2", "--vram-experts-gb", "10", "--ram-experts-gb", "24"]
json.dump(g, open("$W/cfgB.json", "w"), indent=1)
print("A:", " ".join(d["args"])[:180]); print("B:", " ".join(g["args"]))
PY

echo "### start A: Qwen3.8 IQ3_S, ctx 32k, mmap-experts, expert-cache 2048, ple-io direct"
cd $TERM && nohup $PY -m serve.server --engine strata --config $W/cfgA.json --host 127.0.0.1 --port 8081 \
   --ready-file /tmp/A.ready.json > $W/A.log 2>&1 &
wait_health 8081 45; snap

echo "### start B: Hy4-Flash SQ-64, ctx 16k, chunk 1024, dfly2, vram-experts 10 / ram-experts 24"
cd $TERM && nohup $PY -m serve.server --engine strata --config $W/cfgB.json --host 127.0.0.1 --port 8084 \
   --ready-file /tmp/B.ready.json > $W/B.log 2>&1 &
wait_health 8084 45; snap

echo "### soak: 3 rounds x 2 concurrent per side"
A_URL=http://127.0.0.1:8081 B_URL=http://127.0.0.1:8084 bash ~/thor/soak_coexist.sh 3 2 2>&1 | grep -vE "^\s*$"

echo "### 60 s concurrent burst (4 requests per side)"
for i in 1 2 3 4; do
  curl -s -m 300 http://127.0.0.1:8081/v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a 30-line Python class for a ring buffer with tests. Code only.\"}],\"max_tokens\":900}" -o /tmp/burstA$i.json &
  curl -s -m 300 http://127.0.0.1:8084/v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a 30-line Python class for an LRU cache with tests. Code only.\"}],\"max_tokens\":900}" -o /tmp/burstB$i.json &
done
wait
python3 -u - <<'PY'
import json
for n in ("A", "B"):
    ok = 0; tok = 0
    for i in (1, 2, 3, 4):
        try:
            d = json.load(open(f"/tmp/burst{n}{i}.json"))
            u = d.get("usage", {})
            if u.get("completion_tokens"): ok += 1; tok += u["completion_tokens"]
        except Exception as e:
            print(f"  {n}{i} bad json: {e}")
    print(f"  tenant {n}: {ok}/4 requests ok, {tok} completion tokens")
PY
snap
echo "### dmesg NVRM OOM count: $(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"
echo "### hy4 plan:"; grep -hE "^\[gpu\]|^\[plan\]|device free" $W/B.engine.log | tail -3
echo "### qwen memory:"; grep -hE "expert cache|GPU 0:" $W/A.engine.log | tail -2
