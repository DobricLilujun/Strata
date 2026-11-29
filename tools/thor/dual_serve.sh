#!/usr/bin/env bash
# Two Strata serves on one Jetson AGX Thor (122.8 GiB unified pool):
#   A = Qwen3.8-Flash-Next IQ3_S   (--mmap-experts, capped expert cache)
#   B = Tencent Hy4-Flash SQ-64    (capped expert budgets, no Engram)
# Sequential starts, a watchdog, memory snapshots, a chat round on each, NVRM check.
set -u
WS=~/.local/share/strata/Strata-data
WORK=~/strata-thor-work
HY4=~/hy4-bin/strata-hy4
SQ64=$WS/models/hy4-flash-sq-64/Hy4-Flash-SQ-64.strata
PY=~/Strata/.venv/bin/python
cd ~/Strata

snap() { printf 'free=%s avail=%s cached=%s anon=%s (GiB)\n' \
  "$(awk '/^MemFree/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^AnonPages/{print int($2/1048576)}' /proc/meminfo)"; }
wait_health() { for i in $(seq 1 ${2:-90}); do s=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health"); [ "$s" = 200 ] && { echo "port $1 ready after ${i}0s"; return 0; }; sleep 10; done; echo "port $1 NOT ready"; return 1; }
chat() { curl -s -m 180 "http://127.0.0.1:$1/v1/chat/completions" -H 'content-type: application/json' \
  -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}],\"max_tokens\":$3}" \
  | python3 -c 'import json,sys;d=json.load(sys.stdin);u=d.get("usage",{});print("  tok/s=%.1f completion=%s"%(u.get("completion_tokens",0)/max(0.001,d.get("_t",1)) if False else 0,u.get("completion_tokens")), (d.get("choices") or [{}])[0].get("message",{}).get("content","")[:70].replace("\n"," "))' ; }

python3 - "$WORK" "$WS" "$HY4" "$SQ64" <<'PY'
import json, os, sys
work, ws, hy4, sq64 = sys.argv[1:5]
os.makedirs(work, exist_ok=True)
a = json.load(open(os.path.expanduser("~/.local/state/strata/launch/iq3_s-8k.json")))
args = list(a["args"])
if "--mmap-experts" not in args:
    args += ["--mmap-experts"]
a.update(args=args, port=8081, log=os.path.join(work, "A.engine.log"))
json.dump(a, open(os.path.join(work, "cfgA.json"), "w"), indent=1)
b = {"exe": hy4,
     "args": ["--native", sq64, "--no-engram", "--max-context", "8192", "--chunk", "512",
              "--draft", "off", "--vram-experts-gb", "6", "--ram-experts-gb", "16"],
     "cwd": os.path.expanduser("~/hy4-bin"),
     "model_name": "hy4-flash-sq-64",
     "log": os.path.join(work, "B.engine.log"),
     "lib_dirs": [], "port": 8084, "gpu": 0, "gpus_asked": True}
json.dump(b, open(os.path.join(work, "cfgB.json"), "w"), indent=1)
print("cfgA args:", " ".join(a["args"])[:400])
print("cfgB args:", " ".join(b["args"]))
PY

N0=$(dmesg 2>/dev/null | grep -c "NV_ERR_NO_MEMORY"); echo "nvrm_oom_before=$N0"; echo "### baseline"; snap

( while :; do
    av=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    if [ "${av:-999999999}" -lt 6291456 ]; then echo "WATCHDOG avail=$((av/1048576))GiB -> stopping B"; pkill -f "serve.server.*8084"; break; fi
    sleep 5
  done ) & WD=$!

echo "### start A (qwen38 IQ3_S, mmap-experts, cache 2048, ctx 8k)"
nohup $PY -m serve.server --engine strata --config $WORK/cfgA.json --host 127.0.0.1 --port 8081 \
   --ready-file /tmp/A.ready.json > $WORK/A.log 2>&1 &
wait_health 8081 45; snap

echo "### start B (hy4 SQ-64, vram-experts 6 / ram-experts 16, ctx 8k)"
nohup $PY -m serve.server --engine strata --config $WORK/cfgB.json --host 127.0.0.1 --port 8084 \
   --ready-file /tmp/B.ready.json > $WORK/B.log 2>&1 &
wait_health 8084 30; snap

echo "### chat on A"; time curl -s -m 180 http://127.0.0.1:8081/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Explain unified memory in two sentences."}],"max_tokens":96}' | head -c 260; echo
echo "### chat on B"; time curl -s -m 300 http://127.0.0.1:8084/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Explain unified memory in two sentences."}],"max_tokens":96}' | head -c 260; echo
echo "### concurrent (A and B at once)"
curl -s -m 300 http://127.0.0.1:8081/v1/chat/completions -H 'content-type: application/json' -d '{"model":"auto","messages":[{"role":"user","content":"List 8 facts about Blackwell GPUs."}],"max_tokens":160}' -o /tmp/Aconc.json &
curl -s -m 300 http://127.0.0.1:8084/v1/chat/completions -H 'content-type: application/json' -d '{"model":"auto","messages":[{"role":"user","content":"List 8 facts about Jetson Thor."}],"max_tokens":160}' -o /tmp/Bconc.json &
wait
python3 - <<'PY'
import json
for n in ("A", "B"):
    try:
        d = json.load(open(f"/tmp/{n}conc.json"))
        u = d.get("usage", {})
        c = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
        print(f"{n}: completion_tokens={u.get('completion_tokens')} ok={bool(c)} head={c[:60]!r}")
    except Exception as e:
        print(f"{n}: FAILED {open(f'/tmp/{n}conc.log').read()[:200] if False else e}")
PY
snap
kill $WD 2>/dev/null
N1=$(dmesg 2>/dev/null | grep -c "NV_ERR_NO_MEMORY"); echo "nvrm_oom_after=$N1"
echo "### hy4 engine plan lines"; grep -hE "^\[gpu\]|^\[plan\]|out of memory|Error|error" $WORK/B.engine.log 2>/dev/null | tail -5
echo "### qwen engine memory lines"; grep -hE "expert cache|memory guard|GPU 0:" $WORK/A.engine.log 2>/dev/null | tail -4
echo "### health"; curl -s -m 8 http://127.0.0.1:8081/health | head -c 120; echo; curl -s -m 8 http://127.0.0.1:8084/health | head -c 160; echo
