import random
import struct
import sys
from math import sin
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))


def table(rows=800, seed=3) -> bytes:
    r = random.Random(seed)
    out = ["id,time,city,amount"]
    clock = 1_700_000_000
    for i in range(rows):
        clock += r.randrange(1, 90)
        out.append(f"{5000 + i},{clock},{r.choice(['Delhi', 'Pune', 'Mumbai'])},{r.randrange(10, 9000)}")
    return ("\n".join(out) + "\n").encode()


def sound(samples=8000) -> bytes:
    r = random.Random(5)
    return b"".join(struct.pack("<hh", int(9000 * sin(i * .03) + r.gauss(0, 30)),
                                int(7000 * sin(i * .05) + r.gauss(0, 30))) for i in range(samples))


def shapes() -> dict[str, bytes]:
    """Inputs that have broken compressors before."""
    r = random.Random(11)
    words = [bytes(r.choices(b"abcdefghij", k=r.randrange(2, 9))) for _ in range(200)]
    fib = b"a"
    before = b"b"
    while len(fib) < 6000:
        fib, before = fib + before, fib
    return {
        "empty": b"", "one": b"x", "two": b"ab", "three": b"aaa", "twelve": b"abcabcabcabc",
        "zeros": bytes(70_000), "period 3": b"abc" * 9000, "period 300": bytes(r.randbytes(300)) * 60,
        "all bytes": bytes(range(256)) * 20, "falling": bytes(range(255, -1, -1)) * 5,
        "random": r.randbytes(20_000), "two letters": bytes(r.choices(b"ab", k=9000)),
        "fibonacci": fib, "words": b" ".join(r.choices(words, k=6000)),
        "far repeat": (chunk := r.randbytes(3000)) + r.randbytes(40_000) + chunk,
        "hindi": ("पोटली में बाँधकर रखो। " * 90 + "छोटी पोटली, बड़ा सामान।").encode(),
        "table": table(), "sound": sound(), "skewed": bytes(min(255, int(r.expovariate(.3))) for _ in range(9000)),
    }


SHAPES = shapes()


@pytest.fixture(params=SHAPES, ids=str)
def data(request) -> bytes:
    return SHAPES[request.param]
