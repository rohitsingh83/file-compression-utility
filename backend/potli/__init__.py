"""Potli: a file compressor with every algorithm written from scratch.

    import potli
    potli.pack_files(["reports"], "reports.potli", goal="smallest")
    with potli.Archive("reports.potli") as a:
        text = a.read("reports/january.csv")
"""
from pathlib import Path

from .archive import Archive, Report, Source, TooSmall, collect, pack, repair
from .bits import CorruptData, get_varint, put_varint
from .dictionary import train

__all__ = ["Archive", "CorruptData", "Report", "Source", "TooSmall", "collect", "expand", "pack",
           "pack_files", "repair", "squeeze", "train"]


def pack_files(paths, target, goal="balanced", **options) -> Report:
    """Packs files and folders into `target`. The options are those of `pack`."""
    sources, empty = collect(paths)
    target = Path(target)
    temporary = target.with_name(target.name + ".part")
    try:
        with open(temporary, "w+b") as out:
            report = pack(sources, out, goal, empty=empty, **options)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def squeeze(message: bytes, dictionary: bytes = b"") -> bytes:
    """Packs one short message, with almost no overhead. Both sides need the dictionary."""
    from . import lzr
    size = bytearray()
    put_varint(size, len(message) << 1)
    packed = bytes(size) + lzr.compress(message, 9, dictionary)
    if len(packed) <= len(message):
        return packed
    size = bytearray()
    put_varint(size, len(message) << 1 | 1)
    return bytes(size) + message


def expand(packed: bytes, dictionary: bytes = b"", limit: int = 1 << 24) -> bytes:
    from . import lzr
    size, at = get_varint(packed, 0)
    if size >> 1 > limit:
        raise CorruptData("the message unpacks to more than the allowed size")
    if size & 1:
        return bytes(packed[at:])
    return lzr.decompress(packed[at:], size >> 1, dictionary)
