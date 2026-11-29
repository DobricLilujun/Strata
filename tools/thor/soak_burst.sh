#!/usr/bin/env bash
# Soak + concurrent burst against the two running serves (A=qwen38 :8081, B=hy4 :8084).
set -u
echo "### health before"; for p in 8081 8084; do printf "  :%s " $p; curl -s -m 5 http://127.0.0.1:$p/health | head -c 90; echo; done
N0=$(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY); echo "nvrm_oom_before=$N0"
awk '/^MemFree|^MemAvailable|^AnonPages|^Cached/{printf "  %s = %d GiB\n", $1, $2/1048576}' /proc/meminfo

echo "### soak (3 rounds x 2 concurrent per side)"
A_URL=http://127.0.0.1:8081 B_URL=http://127.0.0.1:8084 bash ~/thor/soak_coexist.sh 3 2 | grep -vE "^\s*$"

echo "### burst: 8 concurrent heavy requests (4 per side, 900 tokens each)"
S=$(date +%s)
for i in 1 2 3 4; do
  curl -s -m 900 http://127.0.0.1:8081/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"auto","messages":[{"role":"user","content":"Write a 40-line Python ring buffer with unit tests. Code only."}],"max_tokens":900}' -o /tmp/bA$i.json &
  curl -s -m 900 http://127.0.0.1:8084/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"auto","messages":[{"role":"user","content":"Write a 40-line Python LRU cache with unit tests. Code only."}],"max_tokens":900}' -o /tmp/bB$i.json &
done
wait
E=$(date +%s)
python3 -u - <<'PY'
import json
for n in "AB":
    ok = tok = 0
    for i in (1, 2, 3, 4):
        try:
            u = json.load(open(f"/tmp/b{n}{i}.json")).get("usage", {})
            if u.get("completion_tokens"): ok += 1; tok += u["completion_tokens"]
        except Exception as e: print(f"  {n}{i}: bad {e}")
    print(f"  tenant {n}: {ok}/4 ok, {tok} tokens")
PY
echo "  burst wall time: $((E-S)) s for 8 requests"
awk '/^MemFree|^MemAvailable|^AnonPages|^Cached/{printf "  %s = %d GiB\n", $1, $2/1048576}' /proc/meminfo
N1=$(dmesg 2>/dev/null | grep -c NV_ERR_NO_MEMORY); echo "nvrm_oom_after=$N1"
echo "### health after"; for p in 8081 8084; do printf "  :%s " $p; curl -s -m 5 http://127.0.0.1:$p/health | head -c 90; echo; done
echo "### engines still alive: $(pgrep -c -f 'components/engine|hy4-bin')"
