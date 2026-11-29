#!/usr/bin/env bash
# The configuration measured best on the Jetson AGX Thor: two Strata serves on one 122.8 GiB
# unified pool, both at close to their single-engine speed.
#
#   cores:  hy4 (0-6)   qwen (7-13)     <- the Thor has 14 non-SMT cores and hy4 runs 7 CPU-expert
#                                          threads (default_threads() = logical/2); giving it fewer
#                                          than 7 cores makes its own threads fight (measured:
#                                          6 cores -> 2.4-2.9 tok/s instead of 8)
#   A  Qwen3.8-Flash-Next IQ3_S  :8081  ctx 32768  --mmap-experts --expert-cache 2048 --ple-io direct
#   B  Hunyuan Hy4-Flash SQ-64   :8084  ctx 16384  --vram-experts-gb 16 --ram-experts-gb 32
#                                          --chunk 1024 --draft dfly2 --no-engram
#   optional gate proxy :8080 (GATE=1) - one engine generates at a time, which keeps every request at
#   its solo speed at the cost of aggregate throughput and queueing (see tools/thor/README.md)
set -u
W=${W:-$HOME/strata-thor-work}
TERM_DIR=${TERM_DIR:-$W/term0222}
PY=${PY:-$HOME/Strata/.venv/bin/python}
CORES_B=${CORES_B:-0-6}      # hy4
CORES_A=${CORES_A:-7-13}     # qwen
GATE=${GATE:-0}
PORT_A=${PORT_A:-8081}
PORT_B=${PORT_B:-8084}
SQ64=${SQ64:-$HOME/.local/share/strata/Strata-data/models/hy4-flash-sq-64/Hy4-Flash-SQ-64.strata}

health() { curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$1/health; }
wait_health() { for i in $(seq 1 ${2:-45}); do [ "$(health $1)" = 200 ] && { echo "  :$1 up ($((i*10))s)"; return 0; }; sleep 10; done; echo "  :$1 NOT up"; return 1; }

python3 - "$W/cfgA.json" "$W/cfgB.json" "$SQ64" "$W" <<'PY'
import json, sys
fa, fb, sq64, w = sys.argv[1:5]
a = json.load(open(fa))
args = list(a["args"])          # keep the model paths / drafter the working config uses

def setflag(flag, val):
    if flag in args:
        args[args.index(flag) + 1] = str(val)
    else:
        args.extend([flag, str(val)])
def addflag(flag):
    if flag not in args:
        args.append(flag)
setflag("--max-context", 32768); setflag("--expert-cache", 2048)
setflag("--ple-io", "direct");  addflag("--mmap-experts")
a["args"] = args
json.dump(a, open(fa, "w"), indent=1)
print("A:", " ".join(args)[:200])

b = json.load(open(fb))
bargs = ["--native", sq64, "--no-engram", "--max-context", "16384", "--chunk", "1024",
         "--draft", "dfly2", "--vram-experts-gb", "16", "--ram-experts-gb", "32"]
b["args"] = bargs
b["tokenizer"] = w + "/hy4-tok2"
json.dump(b, open(fb, "w"), indent=1)
print("B:", " ".join(bargs))
PY
rm -f "$W/hy4-tok2/vocab.json" "$W/hy4-tok2/tokenizer.json" 2>/dev/null

pkill -f "[c]fgA.json"; pkill -f "[c]fgB.json"; pkill -f "[g]ate_proxy.py"; sleep 6

echo "### B (hy4) on cores $CORES_B"
( cd "$TERM_DIR" && nohup taskset -c "$CORES_B" $PY -m serve.server --engine strata --config "$W/cfgB.json" \
    --host 127.0.0.1 --port "$PORT_B" --ready-file /tmp/B.ready.json > "$W/B.log" 2>&1 & )
wait_health "$PORT_B" 40 || exit 1
echo "### A (qwen) on cores $CORES_A"
( cd "$TERM_DIR" && nohup taskset -c "$CORES_A" $PY -m serve.server --engine strata --config "$W/cfgA.json" \
    --host 127.0.0.1 --port "$PORT_A" --ready-file /tmp/A.ready.json > "$W/A.log" 2>&1 & )
wait_health "$PORT_A" 45 || exit 1

if [ "$GATE" = 1 ]; then
  echo "### gate proxy on :8080 (GATE=$GATE_MODE)"
  ( cd "$HOME/thor" && UPSTREAMS="qwen3.8-flash-next-iq3_s=http://127.0.0.1:$PORT_A;hy4-flash-sq-64=http://127.0.0.1:$PORT_B" \
      PORT=8080 GATE="${GATE_MODE:-global}" nohup $PY gate_proxy.py > /tmp/proxy.log 2>&1 & )
  sleep 4; curl -s -m 10 http://127.0.0.1:8080/health | head -c 120; echo
fi

for p in $(pgrep -f "serve.server.*cfg"); do printf "  pid %s cpus=%s\n" "$p" "$(taskset -pc $p 2>/dev/null | awk -F: '{print $2}')"; done
awk '/^MemAvailable|^AnonPages/{printf "  %s=%d GiB ", $1, $2/1048576}' /proc/meminfo; echo
echo "  NVRM OOM lines: $(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"
cat <<DONE
try it:
  python3 $HOME/thor/coexist_client.py --n=1 --maxtok=300 \\
     A=http://127.0.0.1:$PORT_A/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:$PORT_B/hy4-flash-sq-64
DONE
