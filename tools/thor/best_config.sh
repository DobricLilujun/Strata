#!/usr/bin/env bash
# Leave the Thor in the best measured configuration and prove it with a soak.
#   A  Qwen3.8-Flash-Next IQ3_S  :8081  ctx 32k  --mmap-experts --expert-cache 2048 --ple-io direct
#   B  Hunyuan Hy4-Flash SQ-64   :8084  ctx 16k  chunk 1024 dfly2 --vram-experts-gb 16 --ram-experts-gb 32 --no-engram
set -u
W=~/strata-thor-work
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
SQ64=~/.local/share/strata/Strata-data/models/hy4-flash-sq-64/Hy4-Flash-SQ-64.strata

python3 - <<PY
import json
f = "$W/cfgA.json"; d = json.load(open(f)); a = d["args"]
a[a.index("--expert-cache") + 1] = "2048"; d["args"] = a
json.dump(d, open(f, "w"), indent=1); print("A:", " ".join(a))
g = json.load(open("$W/cfgB.json")); b = g["args"]
b[b.index("--vram-experts-gb") + 1] = "16"; b[b.index("--ram-experts-gb") + 1] = "32"
g["args"] = b; g["tokenizer"] = "$W/hy4-tok2"; json.dump(g, open("$W/cfgB.json", "w"), indent=1)
print("B:", " ".join(b))
PY
rm -f $W/hy4-tok2/vocab.json $W/hy4-tok2/tokenizer.json 2>/dev/null
pkill -f "[c]fgA.json"; pkill -f "[c]fgB.json"; sleep 6

wait_health() { for i in $(seq 1 ${2:-45}); do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$1/health)" = 200 ] && { echo "  :$1 up"; return 0; }; sleep 10; done; return 1; }

cd $TERM
nohup $PY -m serve.server --engine strata --config $W/cfgA.json --host 127.0.0.1 --port 8081 --ready-file /tmp/A.ready.json > $W/Afinal.log 2>&1 &
wait_health 8081 45
nohup $PY -m serve.server --engine strata --config $W/cfgB.json --host 127.0.0.1 --port 8084 --ready-file /tmp/B.ready.json > $W/Bfinal.log 2>&1 &
wait_health 8084 45
A_URL=http://127.0.0.1:8081 B_URL=http://127.0.0.1:8084 bash ~/thor/soak_coexist.sh 3 2 | grep -vE "^\s*$"
