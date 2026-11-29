#!/usr/bin/env bash
# The uncensored model that this engine build can actually compute (Q3_K_M experts, native MTP kept),
# measured like every other model on the Thor: speed, the small code bench, the refusal probe.
set -u
W=~/strata-thor-work
T=~/thor
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
UNC=~/.local/share/strata/Strata-data/models/qwen36-uncensored-mtp/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q3_K_L.gguf
TOK36=~/.local/share/strata/Strata-data/packs/qwen36-ud-q4_k_xl/tokenizer
MID=qwen3.6-35b-a3b-uncensored

avail() { awk '/^MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }
oom()   { dmesg 2>/dev/null | grep -cE 'NV_ERR_NO_MEMORY|Out of memory: Killed'; }
clean() {
  for c in cfgB cfgA cfgU3 cfgU4 cfgU5 cfgQ36b; do pkill -f "[c]$c.json" 2>/dev/null; done
  pkill -f "[s]erve.server" 2>/dev/null; pkill -f "[s]trata --serve" 2>/dev/null; pkill -f "[s]trata-hy4 --serve" 2>/dev/null
  sleep 8
  for i in $(seq 1 30); do [ "$(avail)" -ge 70 ] && break; echo "  waiting for room: $(avail) GiB"; sleep 10; done
  echo "  clean: avail=$(avail)GiB oom=$(oom)"
}
serve_start() {   # $1 cfg, $2 port, $3 ready
  rm -f /tmp/$3.ready.json
  ( cd $TERM && nohup $PY -u -m serve.server --engine strata --config $1 --host 127.0.0.1 --port $2 \
      --ready-file /tmp/$3.ready.json > $W/${3}s.log 2>&1 < /dev/null & )
  for i in $(seq 1 80); do
    sleep 5
    curl -s -m5 http://127.0.0.1:$2/health | grep -q '"loaded": *true' && { echo "  ready after $((i*5))s"; return 0; }
  done
  echo "  never loaded: $(tail -3 $W/${3}s.log | tr '\n' ' ' | head -c 240)"; return 1
}
mkcfg() {   # $1 cfg, $2 native, $3 model id, $4 port, $5 ctx, $6 log, $7 extra json, $8 tokenizer
  python3 - "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" <<'PY'
import json, os, sys
cfg, native, mid, port, ctx, log, extra, tok = sys.argv[1:9]
d = {"exe": "component:strata-engine",
     "args": ["--native", native, "--max-context", ctx] + json.loads(extra),
     "cwd": os.path.dirname(native), "tokenizer": tok, "model_name": mid,
     "arch": "qwen35moe", "log": log, "lib_dirs": [], "port": int(port), "gpu": 0, "gpus_asked": True}
json.dump(d, open(cfg, "w"), indent=1)
PY
}

clean
echo "== 1/2 without the MTP drafter"
mkcfg $W/cfgU5.json "$UNC" "$MID" 8085 32768 $W/U5.engine.log '["--prefill","auto"]' "$TOK36"
if serve_start $W/cfgU5.json 8085 U5; then
  $PY -u $T/bench_one.py --url http://127.0.0.1:8085 --model "$MID" --label uncensored-q3km-nomtp
  $PY -u $T/tiny_swbench.py --url http://127.0.0.1:8085 --model "$MID" --label uncensored --only 12 --max-tokens 1200
  $PY -u $T/refusal_probe.py --url http://127.0.0.1:8085 --model "$MID" --label uncensored
fi
echo "  avail=$(avail)GiB oom=$(oom)"

clean
echo "== 2/2 with the native MTP drafter (--mtp 2): speed only"
mkcfg $W/cfgU6.json "$UNC" "$MID" 8085 32768 $W/U6.engine.log '["--prefill","auto","--mtp","2"]' "$TOK36"
if serve_start $W/cfgU6.json 8085 U6; then
  $PY -u $T/bench_one.py --url http://127.0.0.1:8085 --model "$MID" --label uncensored-q3km-mtp2
fi
echo "  avail=$(avail)GiB oom=$(oom)"
clean
echo ALLDONE
