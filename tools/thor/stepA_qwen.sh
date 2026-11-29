#!/usr/bin/env bash
# Step A: one Strata serve (Qwen3.8 IQ3_S) with an explicit cap, measured. Sequential + watchdog.
S=~/.local/share/strata/terminal/current/bin/strata
EL=~/.local/state/strata/launch
snap() { printf 'free=%sGiB avail=%sGiB cached=%sGiB anon=%sGiB\n' \
  "$(awk '/^MemFree/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo)" \
  "$(awk '/^AnonPages/{print int($2/1048576)}' /proc/meminfo)"; }

echo "### baseline"; snap
NO=$(dmesg 2>/dev/null | grep -c "NV_ERR_NO_MEMORY"); echo "nvrm_oom_before=$NO"

# watchdog: if the pool gets thin, kill our own launch before the driver does something worse
( while :; do
    av=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    [ "$av" -lt 8388608 ] && { echo "WATCHDOG: MemAvailable $((av/1048576))GiB -> stopping"; $S launch --stop >/dev/null 2>&1; pkill -f components/engine; break; }
    sleep 5
  done ) & WD=$!

nohup $S launch --no-tui --yes --family qwen --model iq3_s --context 8k --vision off \
      --port 8081 --access local --tune skip \
      --set expert_cache=2048 --set ple_io=direct > ~/A.log 2>&1 &

for i in $(seq 1 60); do
  $S launch --status 2>/dev/null | grep -q "ready at" && break
  grep -qE "engine stopped|Traceback" ~/A.log && break
  sleep 10
done
echo "### status"; $S launch --status 2>&1 | head -3
echo "### one chat request"; curl -s -m 120 http://127.0.0.1:8081/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is unified memory? Answer in two sentences."}],"max_tokens":64}' \
  | head -c 300; echo
echo "### after serve up"; snap
echo "### engine memory lines"; grep -hE "memory guard|expert cache|GPU 0:|conversation cache|PLE table|--batch" $EL/iq3_s-8k.engine.log 2>/dev/null | tail -8
kill $WD 2>/dev/null
NN=$(dmesg 2>/dev/null | grep -c "NV_ERR_NO_MEMORY"); echo "nvrm_oom_after=$NN"
