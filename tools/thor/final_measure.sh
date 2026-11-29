#!/usr/bin/env bash
# The three measurements still missing for the README, run one engine at a time, with a clean box:
# nothing is started until every port is free and the memory of the previous engine is back.
set -u
W=~/strata-thor-work
T=~/thor
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
Q36=~/.local/share/strata/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
UNC=~/.local/share/strata/Strata-data/models/qwen36-uncensored-mtp/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf
TOK36=~/.local/share/strata/Strata-data/packs/qwen36-ud-q4_k_xl/tokenizer

avail() { awk '/^MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }
oom()   { dmesg 2>/dev/null | grep -cE 'NV_ERR_NO_MEMORY|Out of memory: Killed'; }
port_pid() { ss -ltnp 2>/dev/null | awk -v p=":$1 " '$0 ~ p {print $0}'; }

clean() {   # every process that could hold a port or memory, then wait for the room to come back
  pkill -f "after_sweep" 2>/dev/null
  for c in cfgA cfgB cfgQ36 cfgQ36b cfgU cfgU2 cfgU3 cfgU4; do pkill -f "[c]$c.json" 2>/dev/null; done
  pkill -f "[s]erve.server" 2>/dev/null
  pkill -f "[s]trata --serve" 2>/dev/null; pkill -f "[s]trata-hy4 --serve" 2>/dev/null
  sleep 8
  for p in 8081 8084 8085 8086; do
    for i in $(seq 1 12); do ss -ltn 2>/dev/null | grep -q ":$p " || break; sleep 3; done
    ss -ltn 2>/dev/null | grep -q ":$p " && echo "  !! port $p still open: $(port_pid $p | head -c 120)"
  done
  for i in $(seq 1 30); do [ "$(avail)" -ge 62 ] && break; sleep 5; done
  echo "  clean: avail=$(avail)GiB oom=$(oom)"
}

serve_start() {   # $1 cfg, $2 port, $3 ready
  rm -f /tmp/$3.ready.json
  ( cd $TERM && nohup $PY -u -m serve.server --engine strata --config $1 --host 127.0.0.1 --port $2 \
      --ready-file /tmp/$3.ready.json > $W/${3}s.log 2>&1 < /dev/null & )
  # give it time first: serve.server hashes the engine and reads the weights before the ready file
  misses=0
  for i in $(seq 1 60); do
    sleep 4
    [ -f /tmp/$3.ready.json ] && break
    if pgrep -f "[c]$(basename $1 .json).json" >/dev/null; then misses=0; else
      misses=$((misses+1)); [ $misses -ge 4 ] && { echo "  serve.server gone: $(tail -3 $W/${3}s.log | tr '\n' ' ' | head -c 220)"; return 1; }
    fi
  done
  [ -f /tmp/$3.ready.json ] || { echo "  no ready file"; return 1; }
  for i in $(seq 1 100); do curl -s -m5 http://127.0.0.1:$2/health | grep -q '"loaded": *true' && break; sleep 5; done
  curl -s -m5 http://127.0.0.1:$2/health | grep -q '"loaded": *true' || { echo "  never loaded: $(tail -3 $W/${3}s.log | tr '\n' ' ' | head -c 220)"; return 1; }
  curl -s -m 10 http://127.0.0.1:$2/v1/models | head -c 130; echo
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

echo "######## 1/3 aligned Qwen3.6-35B-A3B UD-Q4_K_XL, no MTP"
clean
mkcfg $W/cfgQ36b.json "$Q36" qwen3.6-35b-a3b-ud-q4_k_xl 8086 32768 $W/Q36.engine.log '["--prefill","auto"]' "$TOK36"
if serve_start $W/cfgQ36b.json 8086 Q36; then
  $PY -u $T/bench_one.py --url http://127.0.0.1:8086 --model qwen3.6-35b-a3b-ud-q4_k_xl --label aligned-q36-nomtp
  $PY -u $T/tiny_swbench.py --url http://127.0.0.1:8086 --model qwen3.6-35b-a3b-ud-q4_k_xl --label aligned-q36 --only 12 --max-tokens 1200
  $PY -u $T/refusal_probe.py --url http://127.0.0.1:8086 --model qwen3.6-35b-a3b-ud-q4_k_xl --label aligned-q36
fi
echo "  avail=$(avail)GiB oom=$(oom)"

echo "######## 2/3 uncensored-heretic Q4_K_M (MTP tensors preserved)"
clean
mkcfg $W/cfgU3.json "$UNC" qwen3.6-35b-a3b-uncensored 8085 32768 $W/U3.engine.log '["--prefill","auto"]' "$TOK36"
if serve_start $W/cfgU3.json 8085 U3; then
  $PY -u $T/bench_one.py --url http://127.0.0.1:8085 --model qwen3.6-35b-a3b-uncensored --label uncensored-nomtp
  $PY -u $T/tiny_swbench.py --url http://127.0.0.1:8085 --model qwen3.6-35b-a3b-uncensored --label uncensored --only 12 --max-tokens 1200
  $PY -u $T/refusal_probe.py --url http://127.0.0.1:8085 --model qwen3.6-35b-a3b-uncensored --label uncensored
fi
echo "  avail=$(avail)GiB oom=$(oom)"
# the same file with the native MTP drafter on: speed only
mkcfg $W/cfgU4.json "$UNC" qwen3.6-35b-a3b-uncensored 8085 32768 $W/U4.engine.log '["--prefill","auto","--mtp","2"]' "$TOK36"
clean
if serve_start $W/cfgU4.json 8085 U4; then
  $PY -u $T/bench_one.py --url http://127.0.0.1:8085 --model qwen3.6-35b-a3b-uncensored --label uncensored-mtp2
fi
echo "  avail=$(avail)GiB oom=$(oom)"

echo "######## 3/3 hy4 SQ-64: refusal probe (fixed detector) + code bench (fixed extractor)"
clean
rm -f $W/hy4-tok2/tokenizer.json $W/hy4-tok2/vocab.json 2>/dev/null
if serve_start $W/cfgB.json 8084 B; then
  $PY -u $T/refusal_probe.py --url http://127.0.0.1:8084 --model hy4-flash-sq-64 --label hy4
  $PY -u $T/tiny_swbench.py --url http://127.0.0.1:8084 --model hy4-flash-sq-64 --label hy4 --only 12 --max-tokens 1400
fi
echo "  avail=$(avail)GiB oom=$(oom)"
clean
echo ALLDONE
