#!/usr/bin/env bash
# The decisive comparison: does a global gate (one engine generating at a time) keep every request at
# its single-engine speed?  Same two serves, same prompts, four measurements.
set -u
W=~/strata-thor-work
T=$HOME/thor
PY=~/Strata/.venv/bin/python
CLI=$T/coexist_client.py

pkill -f "[g]ate_proxy.py"; sleep 2
echo "### control: no proxy, 1 request per engine at the same time"
$PY $CLI --label no-gate-1plus1 --n=1 --maxtok=300 \
   A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8084/hy4-flash-sq-64

echo "### GATE=global: the same 2 requests through the proxy"
( cd $T && UPSTREAMS='qwen3.8-flash-next-iq3_s=http://127.0.0.1:8081;hy4-flash-sq-64=http://127.0.0.1:8084' \
    PORT=8080 GATE=global nohup $PY gate_proxy.py > /tmp/proxy.log 2>&1 & )
sleep 4
echo -n "  proxy gate: "; curl -s -m 10 http://127.0.0.1:8080/health | head -c 40; echo
$PY $CLI --label global-1plus1 --n=1 --maxtok=300 \
   A=http://127.0.0.1:8080/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8080/hy4-flash-sq-64

echo "### GATE=global, 2 + 2 concurrent (the queue is where the time goes, not the speed)"
$PY $CLI --label global-2plus2 --n=2 --maxtok=300 \
   A=http://127.0.0.1:8080/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8080/hy4-flash-sq-64

echo "### no gate, 2 + 2 concurrent (same load, both engines decoding together)"
$PY $CLI --label no-gate-2plus2 --n=2 --maxtok=300 \
   A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8084/hy4-flash-sq-64

awk '/^MemAvailable|^AnonPages/{printf "  %s=%d GiB ",$1,$2/1048576}' /proc/meminfo; echo
echo "  NVRM OOM lines: $(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"
