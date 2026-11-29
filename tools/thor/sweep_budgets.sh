#!/usr/bin/env bash
# Memory-budget sweep for the two serves on the Thor: what each budget costs the other.
# Measures A (Qwen3.8 IQ3_S :8081) and B (Hy4-Flash SQ-64 :8084) tok/s at each setting.
set -u
W=~/strata-thor-work
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
SQ64=~/.local/share/strata/Strata-data/models/hy4-flash-sq-64/Hy4-Flash-SQ-64.strata

snap() { printf '  free=%s avail=%s cached=%s anon=%s GiB | NVRM OOM lines=%s\n' \
  "$(awk '/^MemFree/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^AnonPages/{print int($2/1048576)}' /proc/meminfo)" \
  "$(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"; }

wait_health() { for i in $(seq 1 ${2:-45}); do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$1/health)" = 200 ] && return 0; sleep 10; done; return 1; }

# one timed request per side, run at the same time
measure() {
  curl -s -m 600 http://127.0.0.1:8081/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"auto","messages":[{"role":"user","content":"List 20 short facts about the ocean, numbered."}],"max_tokens":400}' -o /tmp/mA.json &
  local pa=$!
  curl -s -m 600 http://127.0.0.1:8084/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"auto","messages":[{"role":"user","content":"List 20 short facts about Jupiter, numbered."}],"max_tokens":400}' -o /tmp/mB.json &
  local pb=$!
  local s=$(date +%s)
  wait $pa; local ta=$(( $(date +%s) - s ))
  wait $pb; local tb=$(( $(date +%s) - s ))
  python3 -u - "$ta" "$tb" <<'PY'
import json, sys
ta, tb = int(sys.argv[1]), int(sys.argv[2])
for n, t in (("A qwen38/IQ3_S", ta), ("B hy4/SQ-64", tb)):
    try:
        u = json.load(open(f"/tmp/m{n[0]}.json")).get("usage", {})
        k = u.get("completion_tokens", 0)
        print(f"  {n:16s} {k:4d} tok in {t:3d} s = {k/max(t,1):5.1f} tok/s")
    except Exception as e:
        print(f"  {n:16s} FAILED {e}")
PY
}

setB() {  # $1 vram-experts-gb, $2 ram-experts-gb
  pkill -f "[c]fgB.json"; sleep 5
  python3 -c "
import json,sys; f='$W/cfgB.json'; d=json.load(open(f)); a=d['args']
for k,v in (('--vram-experts-gb','$1'),('--ram-experts-gb','$2')):
    a[a.index(k)+1]=v
d['args']=a; d['tokenizer']='$W/hy4-tok2'; json.dump(d,open(f,'w'),indent=1)"
  rm -rf $W/hy4-tok2/vocab.json $W/hy4-tok2/tokenizer.json 2>/dev/null
  ( cd $TERM && nohup $PY -m serve.server --engine strata --config $W/cfgB.json --host 127.0.0.1 --port 8084 \
      --ready-file /tmp/B.ready.json > $W/Bsweep.log 2>&1 & )
  wait_health 8084 30 || { echo "  B did not come up at vram=$1 ram=$2"; return 1; }
}

setA() {  # $1 expert-cache slots
  python3 -c "
import json; f='$W/cfgA.json'; d=json.load(open(f)); a=d['args']
a[a.index('--expert-cache')+1]='$1'; d['args']=a; json.dump(d,open(f,'w'),indent=1)"
  pkill -f "[c]fgA.json"; sleep 5
  ( cd $TERM && nohup $PY -m serve.server --engine strata --config $W/cfgA.json --host 127.0.0.1 --port 8081 \
      --ready-file /tmp/A.ready.json > $W/Asweep.log 2>&1 & )
  wait_health 8081 45 || { echo "  A did not come up at expert-cache=$1"; return 1; }
}

echo "### point 1: current (A cache 2048 slots; B vram 10 / ram 24)"; snap; measure
echo "### point 2: B raised to vram 16 / ram 32"; setB 16 32 && { sleep 20; snap; measure; }
echo "### point 3: A raised to expert-cache 6144"; setA 6144 && { sleep 20; snap; measure; }
echo "### point 4: B back to vram 10 / ram 24 (A stays 6144)"; setB 10 24 && { sleep 20; snap; measure; }
echo "### final health"; for p in 8081 8084; do printf "  :%s " $p; curl -s -m5 http://127.0.0.1:$p/health | head -c 80; echo; done
