"""Compiles everything once and saves the machine code. `python -m potli.warm` does it ahead."""
import io

from . import Archive, Source, deflate, pack, squeeze, train
from .engine import METHODS, Plan, decode, encode
from .lab import steps, xray


def warm() -> None:
    text = b"".join(b"%d,%d,row %d\n" % (k, k * k % 97, k % 7) for k in range(600))
    for method in METHODS:
        for plan in (Plan(method), Plan(method, "delta", (2, 2)), Plan(method, "columns", (44,))):
            decode(encode(text, plan), len(text))
    deflate.gzip_decompress(deflate.gzip_compress(text))
    squeeze(b"row 1 row 2", train([text[:2000], text[2000:4000]], 512))
    steps("banana")
    xray("banana bandana")
    out = io.BytesIO()
    pack([Source("a.csv", None, text), Source("b.bin", None, bytes(range(256)) * 40)], out, limit=5000, spare=True)
    Archive(out).read("a.csv")


if __name__ == "__main__":
    warm()
