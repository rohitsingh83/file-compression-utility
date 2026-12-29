"""The .potli file: many files, cut into blocks that can be read one at a time.

    "POTLI" 1 0 0 | blocks | spare pieces | index | index again | footer | footer again

The index is JSON, packed with LZ + rANS. While packing, the input waits in a temporary file
and only the packed blocks are held in memory, so large inputs are fine.
"""
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from . import budget, chunker, lzr, parity
from .bits import CorruptData, crc32
from .detect import examine
from .engine import GOALS, METHODS, Choice, Plan, choose, decode, encode, pack_block

MAGIC = b"POTLI\x01\0\0"
FOOTER = struct.Struct("<QIII4s")  # index position, packed size, full size, checksum, end mark
END = b"ILTP"
BLOCK = 1 << 20
BIG_BLOCK = 1 << 23  # when size is all that matters
MAX_BLOCK = 1 << 24
READ = 1 << 22
SMALL_GROUP = 1 << 16


class TooSmall(ValueError):
    """The size limit cannot be met. `best` is the smallest size that was reached."""

    def __init__(self, best: int):
        super().__init__(f"the smallest possible size is about {best:,} bytes")
        self.best = best


@dataclass
class Source:
    """One input file. `path` is where to read it, or `data` holds its bytes."""
    name: str
    path: Path | None = None
    data: bytes | None = None
    modified: int = 0

    def open(self) -> BinaryIO:
        import io
        return io.BytesIO(self.data) if self.path is None else self.path.open("rb")


@dataclass
class BlockReport:
    raw: int
    packed: int
    choice: Choice
    plan: Plan


@dataclass
class Report:
    raw: int = 0
    packed: int = 0
    seconds: float = 0.0
    repeated: int = 0  # bytes not stored again because they were seen before
    spare: int = 0
    rounds: int = 1
    blocks: list[BlockReport] = field(default_factory=list)
    index: dict = field(default_factory=dict)


def collect(paths: Iterable[str | Path]) -> tuple[list[Source], list[str]]:
    """Lists the files under the given paths, and the folders that are empty."""
    sources, empty = [], []
    for given in map(Path, paths):
        if given.is_file():
            sources.append(Source(given.name, given, None, int(given.stat().st_mtime)))
            continue
        if not given.is_dir():
            raise FileNotFoundError(f"no such file or folder: {given}")
        root = given.resolve()
        for folder, folders, files in os.walk(root):
            folders.sort()
            here = PurePosixPath(root.name, Path(folder).relative_to(root).as_posix())
            if not folders and not files:
                empty.append(str(here))
            for name in sorted(files):
                path = Path(folder, name)
                if path.is_file() and not path.is_symlink():
                    sources.append(Source(str(here / name), path, None, int(path.stat().st_mtime)))
    return sources, empty


def _pieces(stream: BinaryIO) -> Iterator[bytes]:
    """Content-defined pieces of a file of any size, reading a few MB at a time."""
    rest = b""
    while True:
        more = stream.read(READ)
        data = rest + more
        ends = chunker.cuts(data)
        at = 0
        for end in ends[:-1] if more else ends:  # the last piece may continue
            yield data[at:end]
            at = int(end)
        rest = data[at:]
        if not more:
            return


def _group(source: Source) -> tuple:
    """Similar files side by side share more context. Packed ones stay apart."""
    with source.open() as f:
        facts = examine(f.read(1 << 16), source.name)
    extension = PurePosixPath(source.name).suffix.lower()
    alone = facts.packed or bool(facts.separator) or facts.text < 0.9
    return facts.packed, facts.text < 0.9, extension, alone, source.name


def _gather(sources: list[Source], spool: BinaryIO, block_size: int, report: Report,
            tick: Callable) -> tuple[list[dict], list[tuple[int, int, str]]]:
    """Writes all new content to `spool`, one long text. Returns the files, each a list of
    [position, length] in that text, and the blocks as (position, length, name)."""
    seen: dict[bytes, tuple[int, int]] = {}  # digest of a piece -> where it is
    files, blocks = [], []
    position = block_start = 0
    block_name = ""
    before = None

    def close_block():
        nonlocal block_start
        if position > block_start:
            blocks.append((block_start, position - block_start, block_name))
        block_start = position

    keyed = sorted(((_group(s), k) for k, s in enumerate(sources)))
    for key, k in keyed:
        source = sources[k]
        if before is not None and key[:4] != before[:4]:
            if position - block_start >= SMALL_GROUP or key[0] or before[0] or key[3]:
                close_block()
        before = key
        parts: list[list[int]] = []
        size = checksum = 0
        digest = hashlib.sha256()
        with source.open() as stream:
            for piece in _pieces(stream):
                size += len(piece)
                digest.update(piece)
                mark = hashlib.blake2b(piece, digest_size=16).digest()
                if mark in seen:
                    at, _ = seen[mark]
                    report.repeated += len(piece)
                    if parts and parts[-1][0] + parts[-1][1] == at:
                        parts[-1][1] += len(piece)
                    else:
                        parts.append([at, len(piece)])
                    continue
                seen[mark] = (position, len(piece))
                spool.write(piece)
                if parts and parts[-1][0] + parts[-1][1] == position:
                    parts[-1][1] += len(piece)
                else:
                    parts.append([position, len(piece)])
                # Blocks of the full size end exactly there, even inside a piece.
                position += len(piece)
                block_name = block_name if position - len(piece) > block_start else source.name
                while position - block_start >= block_size:
                    blocks.append((block_start, block_size, block_name))
                    block_start += block_size
                    block_name = source.name
        report.raw += size
        files.append({"name": source.name, "size": size, "modified": source.modified,
                      "sha256": digest.hexdigest()[:32], "parts": parts})
        tick("reading", len(files), len(sources))
    close_block()
    files.sort(key=lambda f: f["name"])
    return files, blocks


def _write(out: BinaryIO, packed: list[bytes], raw_sizes: list[int], files: list[dict],
           empty: list[str], spare: bool, report: Report) -> int:
    """Lays out the archive and returns its size."""
    out.write(MAGIC)
    body = b"".join(packed)
    index = {
        "files": {key: [f[key] for f in files] for key in ("name", "size", "modified", "sha256")},
        "parts": [[n for part in f["parts"] for n in part] for f in files],
        "folders": empty,
        "blocks": {"raw": raw_sizes, "packed": [len(p) for p in packed],
                   "crc": [crc32(p) for p in packed]},
        "body": len(body),
    }
    out.write(body)
    if spare and body:
        extra, sums = parity.protect(body)
        out.write(extra)
        index["spare"] = {"size": len(extra), "crc": sums}
        report.spare = len(extra)
    plain = json.dumps(index, separators=(",", ":"), ensure_ascii=False).encode()
    coded = lzr.compress(plain, 5)
    at = len(MAGIC) + len(body) + report.spare
    footer = FOOTER.pack(at, len(coded), len(plain), crc32(coded), END)
    copies = 2 if spare else 1
    out.write(coded * copies + footer * copies)
    return at + copies * (len(coded) + len(footer))


def pack(sources: list[Source], out: BinaryIO, goal: str | float = "balanced", *,
         limit: int | None = None, spare: bool = False, empty: list[str] | None = None,
         workers: int | None = None, tick: Callable = lambda *_: None) -> Report:
    """Packs files into `out`.

    goal    "quick", "balanced", "smallest", or a connection speed in bytes per second
    limit   the most bytes the archive may have. It takes the place of the goal.
    spare   add about 6% that can repair damage
    tick    called with (stage, done, total)
    """
    started = time.perf_counter()
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        raise ValueError("two files have the same name")
    price = GOALS[goal] if isinstance(goal, str) else 1 / goal
    workers = workers or os.cpu_count() or 1
    report = Report()
    block_size = BIG_BLOCK if price == math.inf and limit is None else BLOCK
    with tempfile.TemporaryFile() as spool, ThreadPoolExecutor(workers) as pool:
        files, blocks = _gather(sources, spool, block_size, report, tick)

        def load(k: int) -> bytes:
            return os.pread(spool.fileno(), blocks[k][1], blocks[k][0])

        def run(job: Callable, ks: list[int], stage: str) -> list:
            results = []
            for done, result in enumerate(pool.map(job, ks), 1):
                tick(stage, done, len(ks))
                results.append(result)
            return results

        spool.flush()
        everything = list(range(len(blocks)))
        if limit is None:
            def job(k: int):
                data = load(k)
                choice = choose(data, price, workers, blocks[k][2])
                return choice, *pack_block(data, choice, price)
            done = run(job, everything, "packing")
            choices = [d[0] for d in done]
            packed, plans = [d[1] for d in done], [d[2] for d in done]
            report.packed = _write(out, packed, [b[1] for b in blocks], files, empty or [], spare, report)
        else:
            def measure(slowest: float):
                found = run(lambda k: choose(load(k), 0.0, workers, blocks[k][2], slowest=slowest),
                            everything, "measuring")
                return found, [[(t.seconds, t.size, i) for i, t in enumerate(c.trials)] for c in found]

            tried_all = False
            choices, options = measure(1e6)
            packed, plans, current = [b""] * len(blocks), [Plan(METHODS[0])] * len(blocks), {}
            room = 0.0  # what the index and spare pieces take, learned from the last round
            for report.rounds in range(1, 40):
                picked = budget.fit(options, limit - room)
                if picked is None and not tried_all:  # only now is the slowest method worth a try
                    tried_all, current = True, {}
                    choices, options = measure(1.0)
                    picked = budget.fit(options, limit - room)
                if picked is None:
                    picked = [min(range(len(o)), key=lambda i: o[i][1]) for o in options]
                todo = [k for k in everything if current.get(k) != picked[k]]
                results = run(lambda k: encode(load(k), choices[k].trials[picked[k]].plan,
                                               choices[k].facts.stride), todo, "packing")
                for k, block in zip(todo, results):
                    packed[k], plans[k], current[k] = block, choices[k].trials[picked[k]].plan, picked[k]
                    seconds, _, i = options[k][picked[k]]
                    options[k][picked[k]] = (seconds, float(len(block)), i)  # now it is known
                out.seek(0)
                out.truncate()
                report.packed = _write(out, packed, [b[1] for b in blocks], files, empty or [],
                                       spare, report)
                if report.packed <= limit:
                    break
                room = report.packed - sum(map(len, packed))
                if not todo and tried_all:
                    raise TooSmall(report.packed)
        report.blocks = [BlockReport(b[1], len(p), c, plan)
                         for b, p, c, plan in zip(blocks, packed, choices, plans)]
    report.index = {"files": files}
    report.seconds = time.perf_counter() - started
    return report


def _safe_path(root: Path, name: str) -> Path:
    """Refuses names such as ../../etc/passwd that would escape the target folder."""
    pure = PurePosixPath(name)
    if not name or pure.is_absolute() or "\\" in name or ":" in name or "\0" in name \
            or any(part in ("..", ".", "") for part in name.split("/")):
        raise CorruptData(f"unsafe file name in the archive: {name!r}")
    target = root.joinpath(*pure.parts)
    if not target.parent.resolve().is_relative_to(root.resolve()):
        raise CorruptData(f"unsafe file name in the archive: {name!r}")
    return target


class Archive:
    """Reads a .potli file. Opening it reads only the index at the end."""

    def __init__(self, source: str | Path | BinaryIO):
        self._own = isinstance(source, (str, Path))
        self._file: BinaryIO = open(source, "rb") if self._own else source
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.blocks_read = 0
        try:
            self._read_index()
        except CorruptData:
            self.close()
            raise
        except (KeyError, TypeError, ValueError, AttributeError, struct.error) as error:
            self.close()
            raise CorruptData("damaged index") from error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        if self._own:
            self._file.close()

    def _at(self, position: int, size: int) -> bytes:
        self._file.seek(position)
        return self._file.read(size)

    def _read_index(self) -> None:
        self._file.seek(0, 2)
        self.size = self._file.tell()
        if self._at(0, 5) != MAGIC[:5] and self._at(self.size - 4, 4) != END:
            raise CorruptData("this is not a .potli file")
        plain = None
        for back in (1, 2):
            footer = self._at(max(0, self.size - back * FOOTER.size), FOOTER.size)
            if len(footer) < FOOTER.size or footer[-4:] != END:
                continue
            at, packed, full, checksum, _ = FOOTER.unpack(footer)
            if full > 1 << 28 or packed > self.size:
                continue
            for copy in (at, at + packed):
                coded = self._at(copy, packed)
                if len(coded) == packed and crc32(coded) == checksum:
                    plain = lzr.decompress(coded, full)
                    break
            if plain is not None:
                break
        if plain is None:
            raise CorruptData("the index is damaged or cut off")
        index = json.loads(plain)
        f, b = index["files"], index["blocks"]
        self.files = [
            {"name": name, "size": size, "modified": modified, "sha256": digest,
             "parts": list(zip(parts[::2], parts[1::2]))}
            for name, size, modified, digest, parts in
            zip(f["name"], f["size"], f["modified"], f["sha256"], index["parts"], strict=True)]
        self._by_name = {file["name"]: file for file in self.files}
        self.folders = index["folders"]
        self.body = index["body"]
        self.spare = index.get("spare")
        self.blocks = []
        start, position = 0, len(MAGIC)
        for raw, packed, checksum in zip(b["raw"], b["packed"], b["crc"], strict=True):
            if not 0 < raw <= MAX_BLOCK or packed <= 0:
                raise CorruptData("damaged index")
            self.blocks.append({"start": start, "raw": raw, "at": position, "packed": packed, "crc": checksum})
            start += raw
            position += packed
        for file in self.files:
            if sum(n for _, n in file["parts"]) != file["size"] or \
                    any(at < 0 or n <= 0 or at + n > start for at, n in file["parts"]):
                raise CorruptData("damaged index")

    def method_of(self, k: int) -> str:
        first = self._at(self.blocks[k]["at"], 1)
        return METHODS[first[0] & 15].name if first and first[0] & 15 < len(METHODS) else "?"

    def block(self, k: int) -> bytes:
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k]
        b = self.blocks[k]
        packed = self._at(b["at"], b["packed"])
        if len(packed) != b["packed"] or crc32(packed) != b["crc"]:
            raise CorruptData(f"block {k + 1} of {len(self.blocks)} is damaged")
        data = decode(packed, b["raw"])
        self.blocks_read += 1
        self._cache[k] = data
        if len(self._cache) > 4:
            self._cache.popitem(last=False)
        return data

    def _block_at(self, position: int) -> int:
        """Binary search for the block that holds this position."""
        lo, hi = 0, len(self.blocks) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.blocks[mid]["start"] <= position:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def blocks_of(self, name: str) -> list[int]:
        found: set[int] = set()
        for at, n in self._by_name[name]["parts"]:
            found.update(range(self._block_at(at), self._block_at(at + n - 1) + 1))
        return sorted(found)

    def stream(self, name: str) -> Iterator[bytes]:
        """Yields one file in pieces and checks it at the end. Only its own blocks are read."""
        file = self._by_name[name]
        digest = hashlib.sha256()
        for at, n in file["parts"]:
            while n:
                k = self._block_at(at)
                inside = at - self.blocks[k]["start"]
                piece = self.block(k)[inside:inside + n]
                digest.update(piece)
                yield piece
                at += len(piece)
                n -= len(piece)
        if digest.hexdigest()[:32] != file["sha256"]:
            raise CorruptData(f"{name} does not match its checksum")

    def read(self, name: str) -> bytes:
        if name not in self._by_name:
            raise KeyError(name)
        return b"".join(self.stream(name))

    def extract(self, folder: str | Path, names: Iterable[str] | None = None,
                limit: int | None = None) -> int:
        """Writes files under `folder` and returns how many. `limit` caps the total size."""
        root = Path(folder)
        chosen = [self._by_name[n] for n in names] if names is not None else self.files
        targets = [(_safe_path(root, f["name"]), f) for f in chosen]
        if limit is not None and sum(f["size"] for f in chosen) > limit:
            raise CorruptData("the archive unpacks to more than the allowed size")
        root.mkdir(parents=True, exist_ok=True)
        if names is None:
            for name in self.folders:
                _safe_path(root, name).mkdir(parents=True, exist_ok=True)
        for target, file in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Write beside the target and rename, so a damaged file never replaces a good one.
            handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".potli-")
            try:
                with os.fdopen(handle, "wb") as out:
                    for piece in self.stream(file["name"]):
                        out.write(piece)
                os.chmod(temporary, 0o644)
                os.replace(temporary, target)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
            if file["modified"]:
                os.utime(target, (file["modified"], file["modified"]))
        return len(targets)

    def test(self) -> list[int]:
        """Checks every block against its checksum. Returns the damaged ones."""
        return [k for k, b in enumerate(self.blocks)
                if crc32(self._at(b["at"], b["packed"])) != b["crc"]]


def repair(source: str | Path, target: str | Path) -> tuple[int, int]:
    """Writes a repaired copy. Returns (damaged pieces, repaired pieces)."""
    with Archive(source) as archive:
        if not archive.spare:
            raise CorruptData("this archive was made without spare pieces")
        body = bytearray(archive._at(len(MAGIC), archive.body))
        extra = archive._at(len(MAGIC) + archive.body, archive.spare["size"])
        damaged, fixed = parity.repair(body, extra, archive.spare["crc"])
    if Path(source).resolve() != Path(target).resolve():
        shutil.copyfile(source, target)
    with open(target, "r+b") as f:
        f.write(MAGIC)
        f.write(body)
    return damaged, fixed
