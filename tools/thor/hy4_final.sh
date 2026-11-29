#!/usr/bin/env bash
# hy4 SQ-64 on the Thor, alone: refusal probe + the code bench (the two runs that got cut short).
set -u
W=~/strata-thor-work
T=~/thor
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
NEED=${NEED:-72}

avail() { awk '/^MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }
oom()   { dmesg 2>/dev/null | grep -cE 'NV_ERR_NO_MEMORY|Out of memory: Killed'; }

for c in cfgQ36b cfgU3 cfgU4 cfgU2; do pkill -f "[c]$c.json" 2>/dev/null; done
pkill -f "[s]trata --serve" 2>/dev/null
sleep 8
for i in $(seq 1 40); do [ "$(avail)" -ge "$NEED" ] && break; echo "  waiting for room: $(avail) GiB"; sleep 10; done
echo "  avail=$(avail)GiB oom=$(oom)"

rm -f $W/hy4-tok2/tokenizer.json $W/hy4-tok2/vocab.json /tmp/B.ready.json 2>/dev/null
( cd $TERM && nohup $PY -u -m serve.server --engine strata --config $W/cfgB.json --host 127.0.0.1 --port 8084 \
    --ready-file /tmp/B.ready.json > $W/Bs.log 2>&1 < /dev/null & )
for i in $(seq 1 80); do
  sleep 5
  [ -f /tmp/B.ready.json ] && curl -s -m5 http://127.0.0.1:8084/health | grep -q '"loaded": *true' && { echo "  ready after $((i*5))s"; break; }
done
curl -s -m5 http://127.0.0.1:8084/health | head -c 130; echo
$PY -u $T/refusal_probe.py --url http://127.0.0.1:8084 --model hy4-flash-sq-64 --label hy4
$PY -u $T/tiny_swbench.py --url http://127.0.0.1:8084 --model hy4-flash-sq-64 --label hy4 --only 12 --max-tokens 1400
echo "  avail=$(avail)GiB oom=$(oom)"
pkill -f "[c]fgB.json" 2>/dev/null; pkill -f "[s]trata-hy4 --serve" 2>/dev/null
echo DONE
