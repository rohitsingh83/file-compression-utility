"""The quickest method: greedy LZ77 with whole bytes and no entropy coding.

It writes the LZ4 block format, so any LZ4 library can read the result.
    token: 4 bits literal count, 4 bits match length - 4 (15 means "more bytes follow")
"""
import numpy as np

from .bits import CorruptData, as_array
from .jit import fast
from .lz77 import hash4, match_length


@fast
def _put_length(out, o, n):
    while n >= 255:
        out[o] = 255
        o += 1
        n -= 255
    out[o] = n
    return o + 1


@fast
def _put_sequence(out, o, data, anchor, lit, offset, length):
    token = o
    o += 1
    out[token] = min(lit, 15) << 4
    if lit >= 15:
        o = _put_length(out, o, lit - 15)
    out[o:o + lit] = data[anchor:anchor + lit]
    o += lit
    if length:
        out[o], out[o + 1] = offset & 255, offset >> 8
        o += 2
        out[token] |= min(length - 4, 15)
        if length - 4 >= 15:
            o = _put_length(out, o, length - 19)
    return o


@fast
def _encode(data):
    n = len(data)
    out = np.empty(n + n // 255 + 16, dtype=np.uint8)
    head = np.full(1 << 14, -1, dtype=np.int32)
    o = i = anchor = 0
    misses = 0
    while i < n - 12:  # the format wants the last bytes to be literals
        h = hash4(data, i, 14)
        j = head[h]
        head[h] = i
        if j < 0 or i - j > 65535 or data[j] != data[i] or data[j + 1] != data[i + 1] \
                or data[j + 2] != data[i + 2] or data[j + 3] != data[i + 3]:
            misses += 1
            i += 1 + (misses >> 6)  # after many misses in a row, take longer steps
            continue
        misses = 0
        length = 4 + match_length(data, j + 4, i + 4, n - 5)
        o = _put_sequence(out, o, data, anchor, i - anchor, i - j, length)
        i += length
        anchor = i
        if i < n - 12:
            head[hash4(data, i - 2, 14)] = i - 2
    o = _put_sequence(out, o, data, anchor, n - anchor, 0, 0)
    return out[:o].copy()


@fast
def _decode(src, size):
    out = np.empty(size, dtype=np.uint8)
    n = len(src)
    i = o = 0
    while i < n:
        token = int(src[i])
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                if i >= n:
                    return out, False
                b = int(src[i])
                i += 1
                lit += b
                if b != 255:
                    break
        if i + lit > n or o + lit > size:
            return out, False
        out[o:o + lit] = src[i:i + lit]
        i += lit
        o += lit
        if i == n:
            break
        if i + 2 > n:
            return out, False
        offset = int(src[i]) | int(src[i + 1]) << 8
        i += 2
        length = (token & 15) + 4
        if length == 19:
            while True:
                if i >= n:
                    return out, False
                b = int(src[i])
                i += 1
                length += b
                if b != 255:
                    break
        if offset == 0 or offset > o or o + length > size:
            return out, False
        for k in range(o, o + length):  # one byte at a time: a match may overlap itself
            out[k] = out[k - offset]
        o += length
    return out, o == size


def compress(data) -> bytes:
    return _encode(as_array(data)).tobytes()


def decompress(data, size: int) -> bytes:
    out, ok = _decode(as_array(data), size)
    if not ok:
        raise CorruptData("damaged LZ4 block")
    return out.tobytes()
