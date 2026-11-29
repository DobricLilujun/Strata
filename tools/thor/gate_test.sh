#!/usr/bin/env bash
# What does coexistence cost, and does the gate proxy give the speed back?
# Engines (best measured Thor config): A IQ3_S ctx32k --mmap-experts --expert-cache 2048,
#                                      B Hy4 SQ-64 ctx16k --vram-experts-gb 16 --ram-experts-gb 32.
set -u
W=~/strata-thor-work
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
T=$HOME/thor
CLI=$T/coexist_client.py

health() { curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$1/health; }
wait_health() { for i in $(seq 1 ${2:-45}); do [ "$(health $1)" = 200 ] && return 0; sleep 10; done; return 1; }

[ "${FORCE:-1}" = 1 ] || { wait_health 8081 2 && wait_health 8084 2 && { echo "### reusing the two running serves (FORCE=1 to restart)"; REUSE=1; }; }
if [ "${REUSE:-0}" != 1 ]; then
python3 -c "
import json; f='$W/cfgB.json'; d=json.load(open(f)); a=d['args']
a[a.index('--vram-experts-gb')+1]='16'; a[a.index('--ram-experts-gb')+1]='32'; d['args']=a
d['tokenizer']='$W/hy4-tok2'; json.dump(d,open(f,'w'),indent=1)"
rm -f $W/hy4-tok2/vocab.json $W/hy4-tok2/tokenizer.json 2>/dev/null
pkill -f "[c]fgA.json"; pkill -f "[c]fgB.json"; pkill -f "[g]ate_proxy.py"; sleep 6

( cd $TERM && nohup $PY -m serve.server --engine strata --config $W/cfgA.json --host 127.0.0.1 --port 8081 --ready-file /tmp/A.ready.json > $W/Ag.log 2>&1 & )
wait_health 8081 45 || { echo "A down"; exit 1; }
( cd $TERM && nohup $PY -m serve.server --engine strata --config $W/cfgB.json --host 127.0.0.1 --port 8084 --ready-file /tmp/B.ready.json > $W/Bg.log 2>&1 & )
wait_health 8084 40 || { echo "B down"; exit 1; }
fi

echo "### reference: one engine at a time (n=1 each, run after each other)"
$PY $CLI --label soloA --n=1 --maxtok=300 A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s
$PY $CLI --label soloB --n=1 --maxtok=300 B=http://127.0.0.1:8084/hy4-flash-sq-64

echo "### both engines decoding at the same time (2 + 2 concurrent, no gate)"
$PY $CLI --label direct --n=2 --maxtok=300 \
   A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8084/hy4-flash-sq-64

echo "### start the gate proxy (GATE=global: one engine generates at a time)"
( cd $T && UPSTREAMS='qwen3.8-flash-next-iq3_s=http://127.0.0.1:8081;hy4-flash-sq-64=http://127.0.0.1:8084' \
     PORT=8080 GATE=global nohup $PY gate_proxy.py > /tmp/proxy.log 2>&1 & )
sleep 4
echo -n "  /health: "; curl -s -m 10 http://127.0.0.1:8080/health | head -c 220; echo
echo -n "  /v1/models: "; curl -s -m 10 http://127.0.0.1:8080/v1/models | head -c 200; echo

echo "### same 4 requests through the gate"
$PY $CLI --label gated --n=2 --maxtok=300 \
   A=http://127.0.0.1:8080/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8080/hy4-flash-sq-64

echo "### GATE=model (one per engine, engines still overlap) for comparison"
pkill -f "[g]ate_proxy.py"; sleep 2
( cd $T && UPSTREAMS='qwen3.8-flash-next-iq3_s=http://127.0.0.1:8081;hy4-flash-sq-64=http://127.0.0.1:8084' \
     PORT=8080 GATE=model nohup $PY gate_proxy.py > /tmp/proxy.log 2>&1 & )
sleep 3
$PY $CLI --label model-gate --n=2 --maxtok=300 \
   A=http://127.0.0.1:8080/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8080/hy4-flash-sq-64

awk '/^MemAvailable|^AnonPages/{printf "  %s=%d GiB ",$1,$2/1048576}' /proc/meminfo; echo
echo "  NVRM OOM lines: $(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"
