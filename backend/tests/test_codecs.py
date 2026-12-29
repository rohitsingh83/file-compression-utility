"""Every method against a round trip, and against other people's programs as referees."""
import bz2
import gzip
import os
import random
import subprocess
import sys
import zlib
from pathlib import Path

import lz4.block
import numpy as np
import pytest
from conftest import SHAPES

from potli import bwt, deflate, lz4 as own_lz4, lzr, mix, rans
from potli.bits import CorruptData, as_array, bucket, crc32, unbucket

CODECS = {
    "lz4": (own_lz4.compress, own_lz4.decompress),
    "deflate 1": (lambda d: deflate.compress(d, 1), deflate.decompress),
    "deflate 9": (lambda d: deflate.compress(d, 9), deflate.decompress),
    "lzr 1": (lambda d: lzr.compress(d, 1), lzr.decompress),
    "lzr 5": (lambda d: lzr.compress(d, 5), lzr.decompress),
    "lzr 9": (lambda d: lzr.compress(d, 9), lzr.decompress),
    "bwt": (bwt.compress, bwt.decompress),
    "mix": (mix.compress, mix.decompress),
    "mix rows": (lambda d: mix.compress(d, 4), mix.decompress),
}


@pytest.mark.parametrize("codec", CODECS)
def test_round_trip(codec, data):
    pack, unpack = CODECS[codec]
    assert unpack(pack(data), len(data)) == data


@pytest.mark.parametrize("codec", CODECS)
def test_every_short_length(codec):
    pack, unpack = CODECS[codec]
    r = random.Random(1)
    for n in range(40):
        for letters in (1, 2, 256):
            data = bytes(r.randrange(letters) for _ in range(n))
            assert unpack(pack(data), n) == data


@pytest.mark.parametrize("effort", [1, 6, 9])
def test_zlib_reads_our_deflate(data, effort):
    assert zlib.decompress(deflate.compress(data, effort), -15) == data


def test_gzip_reads_our_file_and_we_read_theirs(data):
    assert gzip.decompress(deflate.gzip_compress(data)) == data
    assert deflate.gzip_decompress(gzip.compress(data)) == data
    for strategy in (zlib.Z_HUFFMAN_ONLY, zlib.Z_FIXED, zlib.Z_RLE):
        z = zlib.compressobj(9, zlib.DEFLATED, -15, 9, strategy)
        assert deflate.decompress(z.compress(data) + z.flush(), len(data)) == data


def test_gzip_with_name_and_two_parts(tmp_path):
    path = tmp_path / "named.txt.gz"
    with gzip.open(path, "wb") as f:
        f.write(b"first ")
    blob = path.read_bytes() + gzip.compress(b"second")
    assert deflate.gzip_decompress(blob) == b"first second"


def test_gzip_bomb_is_refused():
    bomb = gzip.compress(bytes(5_000_000))
    with pytest.raises(CorruptData):
        deflate.gzip_decompress(bomb, limit=100_000)


def test_lz4_library_reads_ours_and_we_read_theirs(data):
    assert lz4.block.decompress(own_lz4.compress(data), uncompressed_size=len(data)) == data
    assert own_lz4.decompress(lz4.block.compress(data, store_size=False), len(data)) == data


def test_sizes_against_known_programs():
    data = SHAPES["words"]
    assert len(deflate.compress(data, 9)) < 1.02 * len(zlib.compress(data, 9))
    assert len(bwt.compress(data)) < len(bz2.compress(data))
    assert len(mix.compress(data)) < len(bwt.compress(data))


def test_rans_is_close_to_entropy():
    data = as_array(SHAPES["skewed"])
    counts = np.bincount(data)
    p = counts[counts > 0] / len(data)
    ideal = -(p * np.log2(p)).sum() * len(data) / 8
    assert ideal < len(rans.compress(data)) < 1.02 * ideal + 80


def test_crc_matches_zlib(data):
    assert crc32(data) == zlib.crc32(data)


def test_number_codes():
    for value in [*range(5000), 1 << 20, (1 << 24) - 1, 1 << 24]:
        code, extra, bits = bucket(value)
        base, width = unbucket(code)
        assert base + extra == value and width == bits and extra < 1 << max(bits, 1)


def test_optimal_path_is_not_worse():
    data = SHAPES["words"] + SHAPES["table"]
    assert len(lzr.compress(data, 9)) < len(lzr.compress(data, 5)) < len(lzr.compress(data, 1))


@pytest.mark.parametrize("codec", CODECS)
def test_damaged_input_never_crashes(codec):
    """Flipped bytes, cuts and noise must give an error or wrong bytes, not a crash."""
    pack, unpack = CODECS[codec]
    r = random.Random(7)
    data = SHAPES["table"][:6000]
    good = pack(data)
    for trial in range(300):
        bad = bytearray(good)
        kind = trial % 3
        if kind == 0:
            for _ in range(r.randrange(1, 6)):
                bad[r.randrange(len(bad))] = r.randrange(256)
        elif kind == 1:
            bad = bad[:r.randrange(len(bad))]
        else:
            bad = bytearray(r.randbytes(r.randrange(1, 400)))
        try:
            out = unpack(bytes(bad), len(data))
        except CorruptData:
            continue
        assert len(out) == len(data)


def test_same_bytes_without_the_compiler():
    """The plain Python code and the compiled code must agree exactly."""
    script = ("import sys; sys.path.insert(0, sys.argv[1])\n"
              "from potli import bwt, deflate, lz4, lzr, mix\n"
              "d = b'the cat sat on the mat, the cat ran. ' * 9 + bytes(range(200))\n"
              "for c in (bwt, deflate, lz4, lzr, mix):\n"
              "    z = c.compress(d); assert c.decompress(z, len(d)) == d; print(z.hex())\n"
              "print(lzr.compress(d, 9).hex())\n")
    root = str(Path(__file__).parents[1])
    runs = [subprocess.run([sys.executable, "-c", script, root], capture_output=True, text=True,
                           env={**os.environ, "NUMBA_DISABLE_JIT": off}) for off in "01"]
    assert runs[1].returncode == 0, runs[1].stderr
    assert runs[0].stdout == runs[1].stdout != ""
