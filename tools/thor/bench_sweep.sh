#!/usr/bin/env bash
# One engine at a time on the Thor, speed sweep: hy4 budgets first, then qwen expert-cache budgets.
# Nothing runs twice at once; every run is stopped and its port is verified closed before the next.
#
#   bash ~/thor/bench_sweep.sh            # hy4 configs + qwen configs
#   bash ~/thor/bench_sweep.sh hy4        # only the hy4 configs
set -u
W=~/strata-thor-work
T=~/thor
PY=~/Strata/.venv/bin/python
TERM=$W/term0222           # patched 0.2.22 terminal (is_thor -> --mmap-experts)
SQ64=~/.local/share/strata/Strata-data/models/hy4-flash-sq-64/Hy4-Flash-SQ-64.strata
PACK=~/.local/share/strata/Strata-data/packs/iq3_s
MODEL=~/.local/share/strata/Strata-data/models/IQ3_S/strata-qwen3.8-flash-next-IQ3_S
SUM=$W/sweep_summary.txt
WHAT=${1:-all}

echo "=== sweep $(date -Is)" > $SUM
free_g() { awk '/^MemAvailable/{printf "%d GiB", $2/1048576}' /proc/meminfo; }
port_open() { ss -ltn 2>/dev/null | grep -q ":$1 "; }

stop_all() {
  pkill -f "[c]fgA.json" 2>/dev/null; pkill -f "[c]fgB.json" 2>/dev/null; pkill -f "[c]fgU.json" 2>/dev/null
  sleep 6
  for p in 8081 8084 8085; do
    for i in $(seq 1 15); do port_open $p || break; sleep 2; done
    port_open $p && { echo "  !! port $p still open"; pkill -9 -f "[c]fg.$p" 2>/dev/null; sleep 3; }
  done
}

# serve a config, wait for ITS OWN ready file, then for the model to be loaded
serve() {  # $1 cfg file, $2 port, $3 ready name, $4 stdout log
  local rf=/tmp/$3.ready.json
  rm -f $rf
  ( cd $TERM && nohup $PY -m serve.server --engine strata --config $1 --host 127.0.0.1 --port $2 \
      --ready-file $rf > $4 2>&1 < /dev/null & )
  for i in $(seq 1 60); do [ -f $rf ] && break; sleep 3; done
  [ -f $rf ] || { echo "  no ready file (serve log: $(tail -2 $4 | tr '\n' ' ' | head -c 200))"; return 1; }
  for i in $(seq 1 60); do
    curl -s -m 5 http://127.0.0.1:$2/health | grep -q '"loaded": *true' && break
    sleep 5
  done
  curl -s -m 5 http://127.0.0.1:$2/health | grep -q '"loaded": *true' || { echo "  never loaded"; return 1; }
  curl -s -m 10 http://127.0.0.1:$2/v1/models | head -c 110 | sed 's/^/  model: /; s/$/\n/'
}

bench() {  # $1 label, $2 port, $3 model id
  $PY $T/bench_one.py --url http://127.0.0.1:$2 --model $3 --label "$1" 2>&1 | tee /tmp/b_$1.txt | tail -5
  grep '^###' /tmp/b_$1.txt >> $SUM
  echo "  avail=$(free_g)  NVRM OOM=$(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"
}

startB() {  # $1 label, $2 vram, $3 ram, $4 chunk, $5 draft, $6 ctx
  python3 - "$W/cfgB.json" "$W" <<'PY'
import json, sys
f, w = sys.argv[1], sys.argv[2]
d = json.load(open(f))
d["tokenizer"] = f"{w}/hy4-tok2"          # the DeepSeek guard reads the "pre" marker in tokenizer.json
PY
  python3 - "$W/cfgB.json" "$SQ64" "$2" "$3" "$4" "$5" "$6" <<'PY'
import json, sys
f, sq, vram, ram, chunk, draft, ctx = sys.argv[1:8]
d = json.load(open(f))
d["args"] = ["--native", sq, "--no-engram", "--max-context", ctx, "--chunk", chunk,
             "--draft", draft, "--vram-experts-gb", vram, "--ram-experts-gb", ram]
json.dump(d, open(f, "w"), indent=1)
print("  args:", " ".join(d["args"]))
PY
  rm -f $W/hy4-tok2/tokenizer.json $W/hy4-tok2/vocab.json 2>/dev/null   # the DeepSeek guard reads the "pre" marker in tokenizer.json
  serve $W/cfgB.json 8084 B $W/Bs.log || { echo "$1: START FAILED" | tee -a $SUM; stop_all; return 1; }
  echo "  engine: $(grep -hE '^\[hybrid\].*in host RAM|device free' $W/B.engine.log | tail -2 | tr '\n' '|' | head -c 200)"
  bench "$1" 8084 hy4-flash-sq-64
  stop_all
}

startA() {  # $1 label, $2 expert-cache, $3 ctx
  python3 - "$W/cfgA.json" "$2" "$3" <<'PY'
import json, sys
f, cache, ctx = sys.argv[1:4]
d = json.load(open(f))
keep = [a for a in d["args"] if a not in ("--expert-cache", "--max-context")
        and not (a.isdigit() and d["args"][d["args"].index(a)-1] in ("--expert-cache", "--max-context"))]
out = []
i = 0
while i < len(d["args"]):
    a = d["args"][i]
    if a in ("--expert-cache", "--max-context"):
        i += 2; continue
    out.append(a); i += 1
d["args"] = out + ["--expert-cache", cache, "--max-context", ctx]
json.dump(d, open(f, "w"), indent=1)
print("  args:", " ".join(d["args"])[-140:])
PY
  serve $W/cfgA.json 8081 A $W/As.log || { echo "$1: START FAILED" | tee -a $SUM; stop_all; return 1; }
  echo "  engine: $(grep -hE 'expert cache|PLE table|conversation cache' $W/A.engine.log | tail -2 | tr '\n' '|' | head -c 200)"
  bench "$1" 8081 qwen3.8-flash-next-iq3_s
  stop_all
}

echo "########## Hy4-Flash SQ-64, one engine alone on the Thor"
stop_all
startB H1-16-32-c1024-dfly2-16k  16 32 1024 dfly2 16384
startB H2-32-40-c1024-dfly2-16k  32 40 1024 dfly2 16384
startB H3-40-48-c1024-dfly2-32k  40 48 1024 dfly2 32768
startB H4-32-40-c2048-dfly2-16k  32 40 2048 dfly2 16384
startB H5-32-40-c1024-off-16k    32 40 1024 off   16384
startB H6-32-40-c512-dfly2-8k    32 40  512 dfly2  8192
startB H7-24-56-c1024-dfly2-16k  24 56 1024 dfly2 16384

if [ "$WHAT" != hy4 ]; then
  echo "########## Qwen3.8-Flash-Next IQ3_S, one engine alone on the Thor"
  stop_all
  startA Q1-cache2048-ctx32k  2048  32768
  startA Q2-cache8192-ctx32k  8192  32768
  startA Q3-cache16384-ctx8k  16384  8192
fi

echo "########## summary"; column -t -s'|' $SUM 2>/dev/null || cat $SUM
