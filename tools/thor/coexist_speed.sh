#!/usr/bin/env bash
# Why do two serves get slower together, and what is the cheapest way to keep them near single-serve
# speed on one unified-memory box?  Measured per profile on the Thor:
#   P1  B: --vram-experts-gb 16 --ram-experts-gb 32          (hy4 computes 32 GiB of experts on CPU)
#   P2  B: --vram-experts-gb 32 --ram-experts-gb 8           (move that work onto the GPU instead)
#   P3  P2 + CPU split: A taskset 0-7, B taskset 8-13        (hy4's 7 CPU-expert threads stop
#                                                             competing with A for the same cores)
#   P4  P3 but B: --vram-experts-gb 24 --ram-experts-gb 16
# Each profile: A alone, B alone, then A+B at the same time (same 300-token prompt).
set -u
W=~/strata-thor-work
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
SQ64=~/.local/share/strata/Strata-data/models/hy4-flash-sq-64/Hy4-Flash-SQ-64.strata

log() { printf "%s\n" "$*"; }
snap() { printf "    free=%s avail=%s anon=%s cached=%s GiB | NVRM OOM=%s\n" \
  "$(awk '/^MemFree/{print int($2/1048576)}' /proc/meminfo)" "$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^AnonPages/{print int($2/1048576)}' /proc/meminfo)" "$(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo)" \
  "$(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"; }
health() { curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$1/health; }
wait_health() { for i in $(seq 1 ${2:-45}); do [ "$(health $1)" = 200 ] && return 0; sleep 10; done; return 1; }

startA() {  # $1 = cpuset ("all" | "0-7")
  local pre=""
  [ "$1" != all ] && pre="taskset -c $1"
  ( cd $TERM && eval nohup $pre $PY -m serve.server --engine strata --config $W/cfgA.json --host 127.0.0.1 --port 8081 \
      --ready-file /tmp/A.ready.json > $W/Acpu.log 2>&1 & )
  wait_health 8081 45
}
startB() {  # $1 vram-experts-gb, $2 ram-experts-gb, $3 cpuset
  python3 -c "
import json; f='$W/cfgB.json'; d=json.load(open(f)); a=d['args']
a[a.index('--vram-experts-gb')+1]='$1'; a[a.index('--ram-experts-gb')+1]='$2'; d['args']=a
d['tokenizer']='$W/hy4-tok2'; json.dump(d,open(f,'w'),indent=1)"
  rm -f $W/hy4-tok2/vocab.json $W/hy4-tok2/tokenizer.json 2>/dev/null
  local pre=""
  [ "$3" != all ] && pre="taskset -c $3"
  ( cd $TERM && eval nohup $pre $PY -m serve.server --engine strata --config $W/cfgB.json --host 127.0.0.1 --port 8084 \
      --ready-file /tmp/B.ready.json > $W/Bcpu.log 2>&1 & )
  wait_health 8084 40
}

gen() {  # $1 port, $2 tag, $3 topic, $4 maxtok
  curl -s -m 600 http://127.0.0.1:$1/v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"List 25 short numbered facts about $3.\"}],\"max_tokens\":$4}" \
    -o /tmp/g_$2.json
}
report() {  # $1 tag, $2 seconds
  python3 -u - "$1" "$2" <<'PY'
import json, sys
tag, t = sys.argv[1], int(sys.argv[2])
try:
    u = json.load(open(f"/tmp/g_{tag}.json")).get("usage", {})
    k = u.get("completion_tokens", 0)
    print(f"      {tag:8s} {k:4d} tok / {t:3d} s = {k/max(t,1):5.1f} tok/s")
except Exception as e:
    print(f"      {tag:8s} FAILED {e}")
PY
}

measure() {
  gen 8081 warmA "the ocean" 64 >/dev/null 2>&1 || true
  gen 8084 warmB "Jupiter" 64 >/dev/null 2>&1 || true
  log "    -- A alone"
  t0=$SECONDS; gen 8081 aloneA "the ocean" 300; report aloneA $((SECONDS-t0))
  log "    -- B alone"
  t0=$SECONDS; gen 8084 aloneB "Jupiter" 300; report aloneB $((SECONDS-t0))
  log "    -- A and B at the same time"
  t0=$SECONDS
  gen 8081 mixA "volcanoes" 300 & pa=$!
  gen 8084 mixB "glaciers" 300 & pb=$!
  wait $pa; wait $pb; t=$((SECONDS-t0))
  report mixA $t; report mixB $t
  snap
}

stop() { pkill -f "[c]fgA.json"; pkill -f "[c]fgB.json"; sleep 6; }

log "### P1: B vram 16 / ram 32, no CPU split"
stop; startA all && startB 16 32 all && measure

log "### P2: B vram 32 / ram 8 (experts onto the GPU), no CPU split"
pkill -f "[c]fgB.json"; sleep 6; startB 32 8 all && measure

log "### P3: same as P2, CPU split A=0-7 B=8-13"
stop; startA 0-7 && startB 32 8 8-13 && measure

log "### P4: B vram 24 / ram 16, CPU split A=0-7 B=8-13"
pkill -f "[c]fgB.json"; sleep 6; startB 24 16 8-13 && measure

log "### done: health"
for p in 8081 8084; do printf "  :%s %s\n" "$p" "$(health $p)"; done
