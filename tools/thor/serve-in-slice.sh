#!/usr/bin/env bash
# Start one Strata serve inside its own memory slice (Layer B), so a unified-memory overshoot kills
# THIS tenant instead of the neighbour or the box.  Needs the slices from root-protect-thor.sh.
#
#   bash tools/thor/serve-in-slice.sh strata-a 8081 -- ~/Strata/.venv/bin/python -m serve.server \
#        --engine strata --config ~/strata-thor-work/cfgA.json --host 127.0.0.1 --port 8081
#
# The engine's own guard reads the cgroup and switches to "source: cgroup", which is what keeps it
# from pinning the PLE table and the expert arena on top of the neighbour's working set.
set -uo pipefail
slice=${1:?slice (strata-a | strata-b | vllm)}; shift
port=${1:?port}; shift
[ "${1:-}" = "--" ] && shift
cmd=("$@"); [ ${#cmd[@]} -gt 0 ] || { echo "give the serve command after --"; exit 2; }

# keep the engine's idea of the ceiling equal to the slice's, so its parking/conversation-cache
# sizing does not plan around memory the cgroup will not give it
limit=$(/usr/bin/systemctl show "$slice.slice" -p MemoryMax --value 2>/dev/null | tr -d ' ')
case "$limit" in *[0-9]*) : ;; *) limit="" ;; esac
env=()
[ -n "$limit" ] && env+=( "STRATA_MEMORY_LIMIT_MIB=$(( limit / 1048576 ))" )

run=( systemd-run --slice="$slice.slice" --unit="${slice}-${port}" --collect --remain-after-exit
      --property=StandardOutput=journal --property=StandardError=journal )
for e in ${env[@]+"${env[@]}"}; do run+=( --setenv="$e" ); done
exec "${run[@]}" "${cmd[@]}"
