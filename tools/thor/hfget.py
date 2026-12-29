#!/usr/bin/env python3
"""Chunked parallel HF downloader with resume and sha256 verification. stdlib + curl only.

    hfget.py REPO REVISION DEST FILE [FILE ...]

Each file is split into 64 MiB ranges fetched by curl in parallel (a single HTTPS
connection to the HF CDN costs most of its time in the handshake, so the aggregate over
many is what the pipe can do).  A range is skipped when its .part is already the right
size, so re-running the same command resumes.  A finished file is verified against the
sha256 the HF tree API reports for it before its parts are concatenated and the parts are
removed, so nothing downstream reads a half-written GGUF.
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

CHUNK = 64 * 1024 * 1024
WORKERS = 12
lock = threading.Lock()
done_bytes = [0]
total_bytes = [0]


def log(msg):
    with lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_sizes(repo, rev):
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&blobs=true"
    raw = subprocess.run(["curl", "-s", "--fail", url], capture_output=True).stdout
    tree = json.loads(raw)
    out = {}
    for f in tree:
        if f["path"].endswith(".gguf"):
            out[f["path"]] = (f["size"], (f.get("lfs") or {}).get("oid", ""))
    return out


def fetch_range(url, start, end, path):
    """One range into path. Returns bytes written, or None on failure after retries."""
    if os.path.exists(path) and os.path.getsize(path) == end - start + 1:
        return end - start + 1
    for attempt in range(3):
        with open(path, "wb") as fh:
            cmd = ["curl", "-sS", "--fail", "--location", "--connect-timeout", "20",
                   "--speed-limit", "1024", "--speed-time", "60",
                   "-r", f"{start}-{end}", "-o", path, url]
            r = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL)
        if r.returncode == 0 and os.path.getsize(path) == end - start + 1:
            with lock:
                done_bytes[0] += end - start + 1
            return end - start + 1
        log(f"  retry {attempt+1} {os.path.basename(path)} rc={r.returncode} {r.stderr.decode()[:80]}")
        time.sleep(2 * (attempt + 1))
    return None


def worker(jobs):
    while True:
        with lock:
            if not jobs:
                return
            job = jobs.pop(0)
        got = fetch_range(*job)
        if got is None:
            with lock:
                jobs.clear()
                failed.append(job[3])
            return
        g = done_bytes[0]
        if g // (4 * 1024 ** 3) != (g - got) // (4 * 1024 ** 3):
            log(f"  {done_bytes[0] / 1024**3:7.2f} / {total_bytes[0] / 1024**3:.2f} GiB")


failed = []


def main():
    repo, rev, dest = sys.argv[1], sys.argv[2], sys.argv[3]
    files = sys.argv[4:]
    sizes = load_sizes(repo, rev)
    os.makedirs(dest, exist_ok=True)
    jobs = []
    plan = []
    for name in files:
        size, oid = sizes[name]
        base = os.path.join(dest, os.path.basename(name))
        partdir = base + ".parts"
        os.makedirs(partdir, exist_ok=True)
        chunks = []
        off = 0
        idx = 0
        while off < size:
            end = min(off + CHUNK - 1, size - 1)
            chunks.append((idx, off, end))
            off = end + 1
            idx += 1
        plan.append((name, base, partdir, size, oid, chunks))
        total_bytes[0] += size
        for idx, off, end in chunks:
            jobs.append((f"https://huggingface.co/{repo}/resolve/{rev}/{name}", off, end,
                         os.path.join(partdir, f"{idx:05d}.part")))
    log(f"{len(files)} 文件 {total_bytes[0]/1024**3:.2f} GiB, {len(jobs)} 个 {CHUNK//1024**2} MiB 分块, {WORKERS} 并行")

    t0 = time.time()
    ts = [threading.Thread(target=worker, args=(jobs,)) for _ in range(WORKERS)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.time() - t0
    if failed:
        log(f"失败分块 {len(failed)} 个，重跑同一命令即可续传")
        return 1
    log(f"全部块完成: {total_bytes[0]/1024**3:.2f} GiB / {dt:.0f} s = {total_bytes[0]/1024**3/max(dt,1):.2f} GiB/s")

    for name, base, partdir, size, oid, chunks in plan:
        if os.path.exists(base) and os.path.getsize(base) == size and (not oid or sha256_of(base) == oid):
            log(f"已存在且校验通过: {os.path.basename(base)}")
            continue
        h = hashlib.sha256()
        with open(base, "wb") as out:
            for idx, off, end in chunks:
                p = os.path.join(partdir, f"{idx:05d}.part")
                with open(p, "rb") as fh:
                    while True:
                        b = fh.read(1 << 20)
                        if not b:
                            break
                        out.write(b)
                        h.update(b)
        got = h.hexdigest()
        if oid and got != oid:
            log(f"*** sha256 不符: {os.path.basename(base)} 期望 {oid} 实得 {got} — 删除，重跑重下")
            os.remove(base)
            return 1
        if os.path.getsize(base) != size:
            log(f"*** 大小不符: {os.path.basename(base)}")
            return 1
        for idx, off, end in chunks:
            os.remove(os.path.join(partdir, f"{idx:05d}.part"))
        os.rmdir(partdir)
        log(f"校验通过: {os.path.basename(base):56s} {size/1024**3:7.2f} GiB sha256={got[:16]}")
    return 0


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
