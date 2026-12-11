#!/usr/bin/env python3
"""Parallel chunked downloader with resume for HF / ModelScope."""
import argparse
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROXY = "http://agent.baidu.com:8891"
DONE = 0
LOCK = threading.Lock()
TOTAL = 1


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def curl_chunk(url, dest, start, end, retries=8):
    global DONE
    expected = end - start + 1
    if dest.exists() and dest.stat().st_size == expected:
        with LOCK:
            DONE += expected
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        cmd = [
            "curl", "-sL", "--fail", "--connect-timeout", "30", "--max-time", "3600",
            "--speed-limit", "20000", "--speed-time", "30",
            "-r", f"{start}-{end}", "-o", str(dest), url,
        ]
        try:
            r = subprocess.run(cmd, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            r = None
        if r is not None and r.returncode == 0 and dest.exists() and dest.stat().st_size == expected:
            with LOCK:
                DONE += expected
            return True
        time.sleep(min(30, 2 * (attempt + 1)))
    return False


def sha256_file(path, bufsize=64 * 1024 * 1024):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(bufsize)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download(url, dest, size, chunk, pool, sha256=None):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size == size:
        if sha256 is None or sha256_file(dest) == sha256:
            print(f"SKIP {dest}", flush=True)
            return True
        print(f"CHECKSUM MISMATCH, re-downloading {dest}", flush=True)
        dest.unlink()
    parts = dest.parent / (dest.name + ".parts")
    nchunks = max(1, math.ceil(size / chunk))
    futures = []
    for i in range(nchunks):
        s = i * chunk
        e = min(size - 1, s + chunk - 1)
        futures.append(pool.submit(curl_chunk, url, parts / f"{i:06d}", s, e))
    ok = True
    for f in futures:
        if not f.result():
            ok = False
    # Retry failed chunks in rounds so a transient proxy outage does not abort the file.
    for rnd in range(6):
        if ok:
            break
        print(f"retry round {rnd + 1} for {dest}", flush=True)
        time.sleep(min(120, 15 * (rnd + 1)))
        futures = []
        for i in range(nchunks):
            s = i * chunk
            e = min(size - 1, s + chunk - 1)
            futures.append(pool.submit(curl_chunk, url, parts / f"{i:06d}", s, e))
        results = [f.result() for f in futures]
        ok = all(results)
    if not ok:
        print(f"FAIL {dest} (parts kept for resume)", flush=True)
        return False
    tmp = dest.parent / (dest.name + ".tmp")
    written = 0
    with open(tmp, "wb") as out:
        for i in range(nchunks):
            p = parts / f"{i:06d}"
            written += p.stat().st_size
            with open(p, "rb") as src:
                while True:
                    buf = src.read(64 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            p.unlink()
    if written != size:
        print(f"SIZE MISMATCH {dest}: {written} != {size}", flush=True)
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dest)
    try:
        parts.rmdir()
    except OSError:
        pass
    if sha256 is not None:
        actual = sha256_file(dest)
        if actual != sha256:
            print(f"SHA256 MISMATCH {dest}: {actual} != {sha256}", flush=True)
            dest.unlink()
            return False
        print(f"OK   {dest} ({human(size)}) sha256 verified", flush=True)
        return True
    print(f"OK   {dest} ({human(size)})", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--chunk-mb", type=float, default=16)
    args = ap.parse_args()
    chunk = int(args.chunk_mb * 1024 * 1024)
    entries = []
    for line in Path(args.manifest).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        url, dest, size, *rest = line.split("\t")
        entries.append((url, dest, int(size), rest[0] if rest else None))
    global TOTAL
    TOTAL = sum(e[2] for e in entries)
    print(f"manifest {args.manifest}: {len(entries)} files, {human(TOTAL)}", flush=True)
    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    ok = True
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for url, dest, size, sha in entries:
            if not download(url, dest, size, chunk, pool, sha):
                ok = False
                break
    print(f"DONE {args.manifest} ok={ok} downloaded={human(DONE)}", flush=True)
    return 0 if ok else 1


def report():
    last = 0
    while True:
        time.sleep(10)
        with LOCK:
            cur = DONE
        rate = (cur - last) / 10
        last = cur
        pct = 100.0 * cur / TOTAL if TOTAL else 0
        print(f"[progress] {human(cur)}/{human(TOTAL)} {pct:.1f}% {human(rate)}/s", flush=True)


ENV = {**os.environ, "https_proxy": PROXY, "http_proxy": PROXY}

if __name__ == "__main__":
    sys.exit(main())