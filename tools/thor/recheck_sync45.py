#!/usr/bin/env python3
"""Re-measure served throughput for Qwen3.8-Flash-Next IQ3_S on the engine built from the synced tree.

It is not a new harness. It imports the acceleration campaign driver that produced the 2026-12-08
record and changes exactly one thing: the base launch config's `exe`, so the same model, the same
engine arguments, the same tokenizer, the same MTP sidecar and the same suites run against the
0.1.97 engine built from this fork after the v0.2.45 sync. That keeps the numbers comparable with the
record they are being compared to; anything that differs, the script says so instead of hiding it.

  python3 recheck_sync45.py <out-dir> <stage A|B> <arm-id>

Stage A = serving-smoke, stage B = standard-v1 (custom track), exactly as accel_campaign runs them.
"""
import json
import os
import sys
import time

REPO = "/home/sedanrobot2/strata-thor-work"
sys.path.insert(0, os.path.join(REPO, "tools", "thor"))
import accel_campaign as ac  # noqa: E402

ENGINE = os.path.join(REPO, "out-sync45", "engine", "strata")
_load_base_orig = ac.load_base


def load_base(name):
    cfg = _load_base_orig(name)
    cfg["exe"] = ENGINE          # the only change from the 2026-12-08 campaign
    return cfg


ac.load_base = load_base


def main():
    out = sys.argv[1]
    stage = sys.argv[2]
    arm_id = sys.argv[3]
    os.makedirs(os.path.join(out, "arms"), exist_ok=True)
    log_dir = os.path.join(out, "logs")
    os.makedirs(log_dir, exist_ok=True)
    man_path = os.path.join(out, "manifest.json")
    results = json.load(open(man_path)) if os.path.exists(man_path) else []
    tag = "%s:%s" % (stage, arm_id)
    if any(r.get("tag") == tag for r in results):
        print("already done:", tag, flush=True)
        return
    if stage == "A":
        suite, extra = ["--suite", "serving-smoke", "--concurrency", "4", "--request-timeout", "300"], ["--parallel", "4"]
    else:
        suite, extra = (["--suite", "standard-v1", "--track", "custom",
                         "--track-notes", "Thor sm_110 re-measure on the v0.2.45-synced engine, launched from a run config",
                         "--skip-model-hash"], ["--parallel", "4"])
    arm = {a["id"]: a for a in ac.arms()}[arm_id]
    print("=== %s | engine=%s | free=%s GiB" % (tag, ENGINE, ac.free_gib()), flush=True)
    try:
        rec = ac.run_arm(arm, out, suite, extra, log_dir, leaf=arm_id + ("-std" if stage == "B" else ""))
    except Exception as exc:  # keep the manifest honest even on a driver error
        rec = dict(arm_id=arm_id, tag=tag, status="driver_error", error=str(exc))
        ac.stop_all()
    rec["tag"] = tag
    rec["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    rec["engine_binary"] = ENGINE
    rec["engine_version"] = os.popen(ENGINE + " --version 2>&1 | head -1").read().strip()
    results.append(rec)
    with open(man_path, "w") as fh:
        json.dump(results, fh, indent=1)
    print("-> %s free=%s GiB" % (rec.get("status"), ac.free_gib()), flush=True)
    if rec.get("status") != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
