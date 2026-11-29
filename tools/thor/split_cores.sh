#!/usr/bin/env bash
# The CPU split done right: the Thor has 14 non-SMT cores, and hy4 starts 7 CPU-expert threads
# (default_threads() = logical/2), so it must get AT LEAST 7 cores or its own threads fight each
# other - that is what made the earlier 8-13 split slower.  Here: B (hy4) = cores 0-6, A (qwen) = 7-13.
set -u
W=~/strata-thor-work
PY=~/Strata/.venv/bin/python
TERM=$W/term0222
CLI=$HOME/thor/coexist_client.py

health() { curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$1/health; }
wait_health() { for i in $(seq 1 ${2:-45}); do [ "$(health $1)" = 200 ] && return 0; sleep 10; done; return 1; }

python3 -c "
import json; f='$W/cfgB.json'; d=json.load(open(f)); a=d['args']
a[a.index('--vram-experts-gb')+1]='16'; a[a.index('--ram-experts-gb')+1]='32'; d['args']=a
d['tokenizer']='$W/hy4-tok2'; json.dump(d,open(f,'w'),indent=1)"
rm -f $W/hy4-tok2/vocab.json $W/hy4-tok2/tokenizer.json 2>/dev/null
pkill -f "[c]fgA.json"; pkill -f "[c]fgB.json"; sleep 6

echo "### start B (hy4) pinned to cores 0-6"
( cd $TERM && nohup taskset -c 0-6 $PY -m serve.server --engine strata --config $W/cfgB.json --host 127.0.0.1 --port 8084 --ready-file /tmp/B.ready.json > $W/Bp5.log 2>&1 & )
wait_health 8084 40 || { echo "B down"; exit 1; }
grep -E "cpuexp.*pool threads" $W/B.engine.log | tail -1
echo "### start A (qwen) pinned to cores 7-13"
( cd $TERM && nohup taskset -c 7-13 $PY -m serve.server --engine strata --config $W/cfgA.json --host 127.0.0.1 --port 8081 --ready-file /tmp/A.ready.json > $W/Ap5.log 2>&1 & )
wait_health 8081 45 || { echo "A down"; exit 1; }

for p in $(pgrep -f "serve.server.*cfg"); do printf "  pid %s cpus=%s\n" "$p" "$(taskset -pc $p 2>/dev/null | awk -F: '{print $2}')"; done

echo "### A alone"; $PY $CLI --label splitA --n=1 --maxtok=300 A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s
echo "### B alone"; $PY $CLI --label splitB --n=1 --maxtok=300 B=http://127.0.0.1:8084/hy4-flash-sq-64
echo "### both at once, 1 + 1"; $PY $CLI --label split-1plus1 --n=1 --maxtok=300 \
   A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8084/hy4-flash-sq-64
echo "### both at once, 2 + 2"; $PY $CLI --label split-2plus2 --n=2 --maxtok=300 \
   A=http://127.0.0.1:8081/qwen3.8-flash-next-iq3_s B=http://127.0.0.1:8084/hy4-flash-sq-64
awk '/^MemAvailable|^AnonPages/{printf "  %s=%d GiB ",$1,$2/1048576}' /proc/meminfo; echo
echo "  NVRM OOM lines: $(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"
