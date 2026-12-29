"""Looks at a piece of data and says what it is, from its first bytes and its statistics."""
from dataclasses import asdict, dataclass

import numpy as np

from .bits import as_array
from .jit import fast

SAMPLE = 1 << 16

# First bytes -> (name, already compressed)
MAGIC = [
    (b"\x1f\x8b", "gzip file", True), (b"BZh", "bzip2 file", True),
    (b"\xfd7zXZ\0", "xz file", True), (b"\x28\xb5\x2f\xfd", "zstd file", True),
    (b"PK\x03\x04", "zip-based file", True), (b"7z\xbc\xaf\x27\x1c", "7z file", True),
    (b"Rar!", "rar file", True), (b"\xff\xd8\xff", "JPEG picture", True),
    (b"\x89PNG\r\n\x1a\n", "PNG picture", True), (b"GIF8", "GIF picture", True),
    (b"ID3", "MP3 sound", True), (b"\xff\xfb", "MP3 sound", True), (b"OggS", "Ogg sound", True),
    (b"fLaC", "FLAC sound", True), (b"POTLI", "Potli archive", True),
    (b"%PDF", "PDF", False), (b"BM", "BMP picture", False), (b"\x7fELF", "program", False),
    (b"MZ", "program", False), (b"SQLite format 3\0", "SQLite database", False),
]


@dataclass(frozen=True)
class Facts:
    kind: str  # words for people, such as "table" or "text"
    entropy: float  # bits per byte if every byte is taken alone, 0 to 8
    text: float  # share of bytes that are normal text
    separator: int  # the cell separator of a table, or 0
    stride: int  # the distance at which binary data repeats its pattern, or 0
    delta: tuple[int, int] | None  # (stride, width) if differences look simpler
    packed: bool  # already compressed

    def as_dict(self) -> dict:
        return asdict(self)


@fast
def histogram(data):
    counts = np.zeros(256, dtype=np.int64)
    for b in data:
        counts[b] += 1
    return counts


def entropy(data) -> float:
    """Shannon entropy: the fewest bits per byte that any coder of single bytes can reach."""
    counts = histogram(as_array(data))
    p = counts[counts > 0] / max(1, len(data))
    return float(max(0.0, -(p * np.log2(p)).sum()))


@fast
def _repeats(data, limit):
    """How many bytes equal the byte s places earlier, for every distance s."""
    out = np.zeros(limit + 1, dtype=np.int64)
    for s in range(1, limit + 1):
        same = 0
        for i in range(limit, len(data)):
            same += data[i] == data[i - s]
        out[s] = same
    return out


def _find_stride(sample: np.ndarray) -> int:
    """The row length of a picture or the record length of a binary table."""
    limit = min(1024, len(sample) // 8)
    if limit < 4:
        return 0
    piece = sample[:16384]
    share = _repeats(piece, limit)[1:] / max(1, len(piece) - limit)
    best = int(np.argmax(share))
    usual = float(np.median(share))
    if share[best] < usual + 0.08:
        return 0
    # A multiple of the true length scores about the same, so take the first good one.
    good = np.flatnonzero(share >= usual + 0.9 * (share[best] - usual))
    stride = int(good[0]) + 1
    return stride if stride > 1 else 0


def _find_delta(sample: np.ndarray, stride: int) -> tuple[int, int] | None:
    from .transform import _delta
    plain = entropy(sample)
    best, best_bits = None, plain - 0.5  # must save at least half a bit per byte
    options = [(s, 1) for s in (1, 2, 3, 4, 8)] + [(s, 2) for s in (2, 4, 8)]
    if stride > 8:
        options.append((stride, 1))
        if stride % 2 == 0:
            options.append((stride, 2))
    for s, width in options:
        if len(sample) <= 4 * s:
            continue
        out = _delta(sample, s, width)
        half = len(out) // 2
        bits = (entropy(out[:half]) + entropy(out[half:])) / 2 if width == 2 else entropy(out)
        if bits < best_bits - 0.02:
            best, best_bits = (s, width), bits
    return best


def _find_separator(sample: bytes) -> int:
    rows = sample.split(b"\n")[1:-1][:200]
    if len(rows) < 4:
        return 0
    for sep in b",\t;|":
        counts = {row.count(sep) for row in rows}
        if len(counts) == 1 and counts != {0}:
            return sep
    return 0


def is_utf8(sample: bytes) -> bool:
    try:
        sample.decode("utf-8")
        return True
    except UnicodeDecodeError as error:
        return error.start > len(sample) - 4  # only cut off in the middle of a letter


def examine(data, name: str = "") -> Facts:
    data = as_array(data)
    n = len(data)
    if n == 0:
        return Facts("empty", 0.0, 0.0, 0, 0, None, False)
    middle = max(0, (n - SAMPLE) // 2) & ~3
    sample = data[middle:middle + SAMPLE]
    head = data[:32].tobytes()
    bits = entropy(sample)
    counts = histogram(sample)
    controls = int(counts[:9].sum() + counts[11:13].sum() + counts[14:32].sum() + counts[127])
    raw = sample.tobytes()
    start = 0
    while start < min(4, len(raw)) and raw[start] & 0xC0 == 0x80:
        start += 1
    looks_text = controls <= 0.002 * len(sample) and is_utf8(raw[start:])
    text = 1.0 if looks_text else float(counts[32:127].sum() + counts[9:11].sum()) / len(sample)

    for magic, kind, packed in MAGIC:
        if head.startswith(magic) and not (looks_text and len(magic) < 4):
            if packed:
                return Facts(kind, bits, text, 0, 0, None, True)
            break
    else:
        kind = ""
        if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
            kind = "WAV sound"
        elif head[4:8] == b"ftyp":
            return Facts("MP4 video", bits, text, 0, 0, None, True)
    if looks_text:
        separator = _find_separator(raw)
        lower = name.lower()
        first = raw.lstrip()[:1]
        if separator:
            kind = "table"
        elif lower.endswith((".log", ".ndjson", ".jsonl")):
            kind = "log"
        elif lower.endswith(".json") or first in (b"{", b"["):
            kind = "JSON"
        elif lower.endswith((".html", ".xml", ".svg")) or first == b"<":
            kind = "markup"
        elif lower.endswith((".py", ".c", ".h", ".cpp", ".java", ".js", ".ts", ".tsx", ".css", ".rs", ".go")):
            kind = "source code"
        else:
            kind = kind or "text"
        return Facts(kind, bits, text, separator, 0, None, False)
    if bits > 7.95:
        return Facts(kind or "random-looking data", bits, text, 0, 0, None, True)
    stride = _find_stride(sample)
    return Facts(kind or "binary data", bits, text, 0, stride, _find_delta(sample, stride), False)
