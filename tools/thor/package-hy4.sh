#!/usr/bin/env bash
# Package a built strata-hy4 into a Strata engine-component package for Jetson AGX Thor
# (linux-aarch64 / CUDA 13 / sm_110).  Run on the build host; the result is copied to the
# Thor by deploy-thor.sh into <components>/shapes/hy4/engine/<name>/.
#
#   tools/thor/package-hy4.sh build-hy4-thor out/thor
set -euo pipefail

BUILD=${1:?build dir, e.g. build-hy4-thor}
OUT=${2:-out/thor}
BIN="$BUILD/strata-hy4"
[ -x "$BIN" ] || { echo "no executable $BIN (cmake --build $BUILD)"; exit 1; }

# the version the binary itself reports (hy4_main.hip.cpp HY4_VERSION; the standalone build does not pass -DHY4_VERSION)
VERSION=$(sed -n 's/^#define HY4_VERSION "\([0-9.]*\)".*/\1/p' engine/src/hy4flash/run/hy4_main.hip.cpp | head -1)
PLATFORM=linux-aarch64
BACKEND=cuda
VARIANT=cuda13
ARCHS=${ARCHS:-sm_110 compute_110}
PKG="$OUT/$VERSION-$PLATFORM-$BACKEND-$VARIANT"
mkdir -p "$PKG"
cp -a "$BIN" "$PKG/strata-hy4"

printf '{"version": "%s", "source": "tools/thor/package-hy4.sh", "platform": "%s", "archs": "%s", "ptx": true, "cuda": "13.0", "portable": true}\n' \
  "$VERSION" "$PLATFORM" "${ARCHS// /,}" > "$PKG/BUILD.json"

python3 - "$PKG" "$VERSION" "$PLATFORM" "$BACKEND" "$ARCHS" <<'PY'
import hashlib, json, os, sys
pkg, version, platform, backend, archs = sys.argv[1:6]
files = []
for name in sorted(os.listdir(pkg)):
    if name == "engine-component.json":
        continue
    p = os.path.join(pkg, name)
    if not os.path.isfile(p):
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    files.append({"path": name, "sha256": h.hexdigest(), "bytes": os.path.getsize(p)})
manifest = {
    "schema_version": 2,
    "id": "strata-hy4",
    "name": "strata-hy4",
    "version": version,
    "platform": platform,
    "backend": backend,
    "archs": archs.split(),
    "min_driver": {"nvidia": "580.65"},
    "build_id": f"local-{version}-cuda13-aarch64-sm110",
    "entrypoint": "strata-hy4",
    "files": files,
}
with open(os.path.join(pkg, "engine-component.json"), "w") as f:
    json.dump(manifest, f, indent=1)
print("packaged", pkg)
PY
echo "package ready: $PKG"
