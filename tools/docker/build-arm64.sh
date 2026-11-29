#!/bin/sh
# Build a Strata arm64 (NVIDIA GB10 / DGX Spark) image from a linux-aarch64 engine COMPONENT PACKAGE: nothing is compiled here.
#
# The same as docker/build.sh, for the Spark: the Terminal is built for linux-aarch64 and the engine package is an
# aarch64 CUDA 13 package (tools/packaging/build_cuda_linux_aarch64.sh makes one; the host's `strata update` keeps one in
# ~/.local/share/strata/components/engine/).
#
#   tools/docker/build-arm64.sh --engine ~/.local/share/strata/components/engine/0.1.55-linux-aarch64-cuda-cuda13 --tag strata:spark
#
# GPU memory cap: --gpu-memory-limit-mib N bakes the engine's hard cap (STRATA_MEMORY_LIMIT_MIB, MiB) into the image
# (default 92160 = 90 GiB). Override at run time with -e STRATA_MEMORY_LIMIT_MIB=... . On the GB10 the GPU's memory and
# the RAM are one pool, so this is the container's GPU+RAM memory ceiling. Do not use `docker run --memory` instead
# (docs/DOCKER.md: the engine mmaps the model and pins tens of GB).
#
# The model stays OUTSIDE the image: mount the folder with one model's files read-only and set MODEL_PATH at `docker run`
# (docs/DOCKER.md, "Files you already have").
#
#   --engine DIR               the engine package folder (engine-component.json inside); repeatable
#   --tag NAME                 image name (default strata:<version>-aarch64-cuda13)
#   --base IMAGE               base image (default ubuntu:24.04)
#   --repo DIR                 the Strata source tree (default: the one this script is in)
#   --version V                label (default: the engine package's version)
#   --gpu-memory-limit-mib N   the engine's memory cap baked into the image (default 92160)
#   --ctx DIR                  keep the build context here (default: a temporary folder, removed after the build)
#   --no-cache                 docker build --no-cache
#   --ctx-only                 assemble the context and stop
# Environment: STRATA_DOCKER_BUILD_OPTS adds options to `docker build` (for example --network host).
# Nothing is pushed anywhere; the image stays in the local Docker.
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(CDPATH= cd -- "$here/../.." && pwd -P)
tag=""; base=""; version=""; ctx=""; nocache=""; ctxonly=""; gpulimit=92160
engines=""; shape_engines=""
while [ $# -gt 0 ]; do
  case "$1" in
    --engine) engines="$engines
$2"; shift 2 ;;
    --shape-engine) shape_engines="$shape_engines
$2"; shift 2 ;;
    --tag) tag=$2; shift 2 ;;
    --base) base=$2; shift 2 ;;
    --repo) repo=$(CDPATH= cd -- "$2" && pwd -P); shift 2 ;;
    --version) version=$2; shift 2 ;;
    --gpu-memory-limit-mib) gpulimit=$2; shift 2 ;;
    --ctx) ctx=$2; shift 2 ;;
    --no-cache) nocache=--no-cache; shift ;;
    --ctx-only) ctxonly=1; shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "build-arm64.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$engines" ] || { echo "build-arm64.sh: --engine <package folder> is required" >&2; exit 2; }
[ -n "$base" ] || base=ubuntu:24.04
case "$gpulimit" in *[!0-9]*|"") echo "build-arm64.sh: --gpu-memory-limit-mib wants a whole number of MiB" >&2; exit 2 ;; esac

own_ctx=""
if [ -z "$ctx" ]; then ctx=$(mktemp -d "${TMPDIR:-/tmp}/strata-docker-ctx-aarch64.XXXXXX"); own_ctx=1; fi
mkdir -p "$ctx/terminal-src" "$ctx/engine" "$ctx/shapes" "$ctx/docker"
cleanup() { if [ -n "$own_ctx" ] && [ -z "$ctxonly" ]; then rm -rf "$ctx"; fi; }
trap cleanup EXIT

# the commit the sources are from (the build context has no .git; package_terminal.py writes it into the archive's COMMIT)
commit=${STRATA_BUILD_COMMIT:-$(git -C "$repo" rev-parse HEAD 2>/dev/null || true)}
case "$commit" in *[!0-9a-f]*|"") commit="" ;; esac

# 1. the Terminal's sources: exactly what packaging/package_terminal.py copies (the working tree, so local edits are in the image)
cd "$repo"
paths="tools/packaging terminal/bin terminal/strata.py terminal/strata_control terminal/strata_cli terminal/serve terminal/requirements.txt terminal/requirements-monitor.txt docs/MANAGEMENT_PROTOCOL.md docs/TERMINAL_LAUNCH.md terminal/data terminal/bench/prompts/standard-v1 terminal/setup.py terminal/ref/load.py engine/CMakeLists.txt engine/metal/tools/metal_repack.py engine/metal/tools/stream_experts.py engine/third_party/strata-gguf-py"
if git rev-parse --git-dir >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  { git ls-files -z -- $paths ':(glob)terminal/tools/**/*.py'; } | tar --null -T - -cf - | tar -xf - -C "$ctx/terminal-src"
else
  tools_py=$(find terminal/tools -name '*.py')          # nested too
  # shellcheck disable=SC2086
  tar -cf - --exclude='__pycache__' $paths $tools_py | tar -xf - -C "$ctx/terminal-src"
fi

# 2. the engine package(s): hard-linked when on the same file system (no second copy of GBs), copied otherwise
for e in $engines; do
  [ -f "$e/engine-component.json" ] || { echo "build-arm64.sh: $e has no engine-component.json (give the package folder)" >&2; exit 2; }
  plat=$(sed -n 's/.*"platform": *"\([^"]*\)".*/\1/p' "$e/engine-component.json" | head -1)
  [ "$plat" = linux-aarch64 ] || echo "note: $e is platform '$plat', not linux-aarch64 (this builds for the DGX Spark)" >&2
  dest="$ctx/engine/$(basename "$e")"
  rm -rf "$dest"
  cp -al "$e" "$dest" 2>/dev/null || { rm -rf "$dest"; cp -a "$e" "$dest"; }     # (a failed hard-link attempt leaves a half-made folder)
  entry=$(sed -n 's/.*"entrypoint": *"\([^"]*\)".*/\1/p' "$dest/engine-component.json" | head -1)
  if [ -n "$entry" ] && [ -f "$dest/$entry" ] && [ ! -x "$dest/$entry" ]; then
    echo "note: $entry in $e is not executable; making it executable in the image copy"
    cp --remove-destination "$e/$entry" "$dest/$entry" && chmod 0755 "$dest/$entry"
  fi
  [ -n "$version" ] || version=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$e/engine-component.json" | head -1)
done

# 2b. optional shape engine package(s) (e.g. strata-hy4 -> /opt/strata/components/shapes/hy4/engine/<pkg>)
for se in $shape_engines; do
  case "$se" in
    *:*) shape=${se%%:*}; sdir=${se#*:} ;;
    *) sdir=$se; shape=$(sed -n 's/.*"shape": *"\([^"]*\)".*/\1/p' "$sdir/engine-component.json" | head -1) ;;
  esac
  [ -n "$shape" ] || { echo "build-arm64.sh: --shape-engine $se has no shape name" >&2; exit 2; }
  [ -f "$sdir/engine-component.json" ] || { echo "build-arm64.sh: $sdir has no engine-component.json" >&2; exit 2; }
  mkdir -p "$ctx/shapes/$shape/engine"
  sdest="$ctx/shapes/$shape/engine/$(basename "$sdir")"
  rm -rf "$sdest"
  cp -al "$sdir" "$sdest" 2>/dev/null || { rm -rf "$sdest"; cp -a "$sdir" "$sdest"; }
done

# 3. the Dockerfile and the container scripts
cp "$here/Dockerfile.arm64" "$ctx/Dockerfile"
cp "$here/entrypoint.sh" "$here/strata-wrapper.sh" "$here/healthcheck.sh" "$ctx/docker/"
tr -d '\r' < "$here/entrypoint.sh" > "$ctx/docker/entrypoint.sh"          # a checkout with CRLF line ends must not break the scripts
tr -d '\r' < "$here/strata-wrapper.sh" > "$ctx/docker/strata-wrapper.sh"
tr -d '\r' < "$here/healthcheck.sh" > "$ctx/docker/healthcheck.sh"

engine_label=$(for e in $engines; do basename "$e"; done | tr '\n' ' ' | sed 's/ $//')
version=${version:-dev}
[ -n "$tag" ] || tag="strata:$version-aarch64-cuda13"
echo "context: $ctx"
echo "flavor cuda-aarch64, base $base, engine(s): $engine_label, GPU memory cap: ${gpulimit} MiB, tag $tag"
[ -n "$ctxonly" ] && { echo "context kept (--ctx-only)"; exit 0; }

# shellcheck disable=SC2086
docker build $nocache ${STRATA_DOCKER_BUILD_OPTS:-} \
  --build-arg "BASE_IMAGE=$base" \
  --build-arg "STRATA_COMMIT=$commit" --build-arg "STRATA_VERSION=$version" --build-arg "ENGINE_LABEL=$engine_label" \
  --build-arg "GPU_MEMORY_LIMIT_MIB=$gpulimit" \
  -t "$tag" "$ctx"
docker image inspect "$tag" --format 'built {{.RepoTags}} {{.Size}} bytes'
echo "Not pushed anywhere. Size on disk: $(docker image inspect "$tag" --format '{{.Size}}') bytes."
