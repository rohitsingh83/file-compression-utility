"""Measures size and speed against well-known programs and writes data/benchmark.json.

    python tools/benchmark.py CORPUS_FOLDER

CORPUS_FOLDER holds the 12 files of the Silesia corpus, for example from
https://github.com/zlib-ng/corpora. Only the first 2 MiB of each file are used.
zlib, bz2, lzma, zstandard and brotli are here only to compare with. The app never uses them.
"""
import bz2
import io
import json
import lzma
import os
import random
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import brotli
import zstandard

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import potli  # noqa: E402
from potli import bwt, deflate, lz4, lzr, mix  # noqa: E402
from potli.detect import examine  # noqa: E402

SLICE = 1 << 21
OURS = {
    "LZ4": (lz4.compress, lz4.decompress),
    "Deflate": (lambda d: deflate.compress(d, 9), deflate.decompress),
    "LZ + rANS, quick": (lambda d: lzr.compress(d, 1), lzr.decompress),
    "LZ + rANS": (lambda d: lzr.compress(d, 5), lzr.decompress),
    "LZ + rANS, best path": (lambda d: lzr.compress(d, 9), lzr.decompress),
    "BWT": (bwt.compress, bwt.decompress),
    "Context mixing": (lambda d: mix.compress(d, examine(d).stride), mix.decompress),
}
THEIRS = {
    "gzip -9": (lambda d: zlib.compress(d, 9), lambda z, n: zlib.decompress(z)),
    "bzip2 -9": (bz2.compress, lambda z, n: bz2.decompress(z)),
    "xz -9": (lambda d: lzma.compress(d, preset=9), lambda z, n: lzma.decompress(z)),
    "zstd -3": (lambda d: zstandard.compress(d, 3), lambda z, n: zstandard.decompress(z)),
    "zstd -19": (lambda d: zstandard.compress(d, 19), lambda z, n: zstandard.decompress(z)),
    "brotli -11": (lambda d: brotli.compress(d, quality=11), lambda z, n: brotli.decompress(z)),
}
ALL = {**OURS, **THEIRS}
TIMED = ("dickens", "ooffice", "osdb")  # text, a program, a database


def size_of(job: tuple[str, str]) -> int:
    path, name = job
    data = Path(path).read_bytes()[:SLICE]
    pack, unpack = ALL[name]
    packed = pack(data)
    assert unpack(packed, len(data)) == data, (path, name)
    return len(packed)


def speeds(paths: list[Path]) -> dict:
    out = {}
    datas = [p.read_bytes()[:SLICE] for p in paths if p.name in TIMED]
    for name, (pack, unpack) in ALL.items():
        unpack(pack(datas[0][:5000]), 5000)  # compile first
        repeats = 1 if name in ("Context mixing", "LZ + rANS, best path", "brotli -11", "zstd -19", "xz -9") else 3
        best = [0.0, 0.0]
        for data in datas:
            times = []
            for _ in range(repeats):
                a = time.perf_counter()
                packed = pack(data)
                b = time.perf_counter()
                unpack(packed, len(data))
                times.append((b - a, time.perf_counter() - b))
            best[0] += min(t[0] for t in times)
            best[1] += min(t[1] for t in times)
        total = sum(map(len, datas)) / 1e6
        out[name] = {"pack": round(total / best[0], 2), "unpack": round(total / best[1], 2)}
        print(name, out[name], flush=True)
    return out


def folders(paths: list[Path]) -> list[dict]:
    """The whole program against tar and one compressor, on all 12 files together."""
    sources = [potli.Source(p.name, None, p.read_bytes()[:SLICE]) for p in paths]
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w") as t:
        for s in sources:
            info = tarfile.TarInfo(s.name)
            info.size = len(s.data)
            t.addfile(info, io.BytesIO(s.data))
    out = []
    for goal in ("quick", "balanced", "smallest"):
        blob = io.BytesIO()
        report = potli.pack(sources, blob, goal)
        a = potli.Archive(blob)
        assert all(a.read(s.name) == s.data for s in sources)
        out.append({"name": f"Potli, {goal}", "size": report.packed, "seconds": round(report.seconds, 1)})
        print(out[-1], flush=True)
        if goal == "balanced":
            errors = [abs(t.size / b.packed - 1) for b in report.blocks for t in b.choice.trials if t.plan == b.plan]
            print("mean error of the size estimates", sum(errors) / len(errors))
    threads = os.cpu_count()
    for name, pack in (("tar + gzip -9", lambda d: zlib.compress(d, 9)), ("tar + xz -9", lambda d: lzma.compress(d, preset=9)),
                       (f"tar + zstd -19, {threads} threads", zstandard.ZstdCompressor(19, threads=threads).compress)):
        a = time.perf_counter()
        size = len(pack(tar.getvalue()))
        out.append({"name": name, "size": size, "seconds": round(time.perf_counter() - a, 1)})
        print(out[-1], flush=True)
    return out


def messages() -> dict:
    """Short JSON messages, each packed alone."""
    r = random.Random(12)
    def one():
        return json.dumps({"type": r.choice(["payment", "refund"]), "id": f"txn_{r.randrange(16**10):010x}",
                           "status": r.choice(["success", "failed", "pending"]), "amount": r.randrange(100, 90000),
                           "currency": "INR", "method": r.choice(["upi", "card", "netbanking"]),
                           "customer": {"id": r.randrange(10**7), "city": r.choice(["Delhi", "Pune", "Jaipur", "Kochi"])},
                           "created_at": f"2026-12-{r.randrange(1, 30):02}T{r.randrange(24):02}:{r.randrange(60):02}:00Z"}).encode()
    known, new = [one() for _ in range(2000)], [one() for _ in range(1000)]
    dictionary = potli.train(known, 8192)
    assert all(potli.expand(potli.squeeze(m, dictionary), dictionary) == m for m in new[:50])
    return {"raw": sum(map(len, new)), "alone": sum(len(potli.squeeze(m)) for m in new),
            "gzip": sum(len(zlib.compress(m, 9)) for m in new),
            "dictionary": sum(len(potli.squeeze(m, dictionary)) for m in new)}


def main() -> None:
    paths = sorted(p for p in Path(sys.argv[1]).iterdir() if p.is_file())
    print("messages", small := messages(), flush=True)
    timing = speeds(paths)
    whole = folders(paths)
    jobs = [(str(p), name) for name in ALL for p in paths]
    with ProcessPoolExecutor() as pool:
        sizes = list(pool.map(size_of, jobs))
    files = {p.name: {"raw": min(SLICE, p.stat().st_size)} for p in paths}
    for (path, name), size in zip(jobs, sizes):
        files[Path(path).name][name] = size
    result = {
        "cores": os.cpu_count(), "raw": sum(f["raw"] for f in files.values()),
        "methods": [{"name": n, "own": n in OURS, "size": sum(f[n] for f in files.values()), **timing[n]} for n in ALL],
        "files": files, "folders": whole, "messages": small,
    }
    (ROOT / "data" / "benchmark.json").write_text(json.dumps(result, indent=1))
    for m in result["methods"]:
        print(f"{m['name']:<22} {m['size'] / result['raw']:.1%}  {m['pack']} {m['unpack']}")


if __name__ == "__main__":
    main()
