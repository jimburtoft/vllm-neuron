#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download the Ergo MXFP4 release (``Amazon-FMR/Ergo``, 626 GB) with parallel ranged GETs.

  python fetch_release.py --out /nvme/ergo-mx --jobs 16

Same files as ``huggingface-cli download Amazon-FMR/Ergo``; faster on a node with many cores. ``config.json`` is
kept as released (the contrib plugin handles its ``quantization_config``).
"""
import argparse, concurrent.futures as cf, json, os, time, urllib.error, urllib.request

REPO = "Amazon-FMR/Ergo"
BASE = f"https://huggingface.co/{REPO}/resolve/main/"
CHUNK = 256 << 20


def get(url, a=None, b=None, tries=60):
    for i in range(tries):
        try:
            req = urllib.request.Request(url)
            if a is not None:
                req.add_header("Range", f"bytes={a}-{b - 1}")
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            time.sleep(min(60, 5 * (i + 1)) if e.code == 429 else 3)
        except Exception:  # noqa: BLE001
            time.sleep(3)
    raise RuntimeError(f"failed {url} [{a}:{b}]")


def size_of(url):
    req = urllib.request.Request(url, method="HEAD")
    for i in range(30):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return int(r.headers["Content-Length"])
        except Exception:  # noqa: BLE001
            time.sleep(3)
    raise RuntimeError("HEAD failed " + url)


def fetch(name, out):
    dst = os.path.join(out, name)
    url = BASE + name
    n = size_of(url)
    if os.path.exists(dst) and os.path.getsize(dst) == n:
        return name, n, 0.0
    t0 = time.time()
    with open(dst + ".part", "wb") as f:
        f.truncate(n)
    def piece(o):
        data, _ = get(url, o, min(o + CHUNK, n))
        with open(dst + ".part", "r+b") as f:
            f.seek(o)
            f.write(data)
    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(piece, range(0, n, CHUNK)))
    os.replace(dst + ".part", dst)
    return name, n, time.time() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    idx = json.loads(get(BASE + "model.safetensors.index.json")[0])
    open(os.path.join(a.out, "model.safetensors.index.json"), "w").write(json.dumps(idx))
    for fn in ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "LICENSE.md"):
        try:
            open(os.path.join(a.out, fn), "wb").write(get(BASE + fn)[0])
        except urllib.error.HTTPError:
            pass
    shards = sorted(set(idx["weight_map"].values()))
    t0 = time.time(); tot = 0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for name, n, dt in ex.map(lambda s: fetch(s, a.out), shards):
            tot += n
            print(f"{name} {n/1e9:.1f} GB {dt:.0f}s total {tot/1e9:.0f} GB {tot/1e9/max(time.time()-t0,1)*8:.1f} Gb/s", flush=True)
    print("done", len(shards), "shards", tot / 1e9, "GB")


if __name__ == "__main__":
    main()
