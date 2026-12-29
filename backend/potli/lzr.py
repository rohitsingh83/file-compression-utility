"""LZ77 with a large window, and rANS for what is left. The all-rounder.

A block is split into streams that each have their own statistics: literals, literal-run
lengths, match lengths and offsets. Large numbers put their low bits in one more stream.
"""
import numpy as np

from . import rans
from .bits import CorruptData, as_array, bucket, get_varint, put_varint, unbucket
from .jit import fast
from .lz77 import MIN_MATCH, offset_bucket, parse, parse_optimal

WINDOW = 1 << 24


@fast
def _split(data, start, lits, mlen, off):
    count = len(lits)
    literals = np.empty(lits.sum(), dtype=np.uint8)
    codes = np.zeros((3, count), dtype=np.uint8)
    extra = np.zeros(count * 12 + 16, dtype=np.uint8)
    buffer = filled = at = 0
    i, t, last = start, 0, 0
    for k in range(count):
        literals[t:t + lits[k]] = data[i:i + lits[k]]
        t += lits[k]
        i += lits[k] + mlen[k]
        for stream in range(3):
            if stream == 0:
                code, value, bits = bucket(lits[k])
            elif stream == 1:  # code 0 means there is no match, only at the end
                code, value, bits = bucket(mlen[k] - MIN_MATCH + 1 if mlen[k] else 0)
            else:
                code, value, bits = offset_bucket(off[k], last)
            codes[stream, k] = code
            buffer |= int(value) << filled
            filled += bits
            while filled >= 8:
                extra[at] = buffer & 255
                at += 1
                buffer >>= 8
                filled -= 8
        last = off[k]
    if filled:
        extra[at] = buffer & 255
        at += 1
    return literals, codes, extra[:at].copy()


@fast
def _join(history, size, literals, codes, extra):
    start = len(history)
    end = start + size
    out = np.empty(end, dtype=np.uint8)
    out[:start] = history
    buffer = filled = at = 0
    i, t, last = start, 0, 0
    value = np.zeros(3, dtype=np.int64)
    for k in range(codes.shape[1]):
        for stream in range(3):
            code = int(codes[stream, k])
            if stream == 2:
                if code == 0:
                    value[2] = last
                    break
                code -= 1
            if code > 60:
                return out, False
            base, bits = unbucket(code)
            while filled < bits:
                if at < len(extra):
                    buffer |= int(extra[at]) << filled
                at += 1
                filled += 8
            value[stream] = base + (buffer & ((1 << bits) - 1))
            buffer >>= bits
            filled -= bits
        run = value[0]
        if run > len(literals) - t or run > end - i:
            return out, False
        out[i:i + run] = literals[t:t + run]
        t += run
        i += run
        offset = last = value[2]
        if value[1] == 0:
            continue
        length = value[1] + MIN_MATCH - 1
        if offset <= 0 or offset > i or length > end - i:
            return out, False
        for p in range(i, i + length):
            out[p] = out[p - offset]
        i += length
    return out, i == end and t == len(literals) and at == len(extra)


def sequences(data, effort: int, start: int = 0):
    if effort >= 9:
        return parse_optimal(data, start, WINDOW, 48, 256, 1)
    depth, nice, lazy = {1: (4, 32, False), 5: (24, 128, True)}[effort]
    return parse(data, start, WINDOW, depth, nice, 1 << 30, lazy, MIN_MATCH)


def compress(data, effort: int = 5, dictionary: bytes = b"") -> bytes:
    """`dictionary` is text both sides already have. Matches may point into it."""
    data = as_array(data)
    full = np.concatenate((as_array(dictionary), data)) if dictionary else data
    parts = _split(full, len(dictionary), *sequences(full, effort, len(dictionary)))
    literals, codes, extra = parts
    out = bytearray()
    put_varint(out, len(literals))
    put_varint(out, codes.shape[1])
    streams = [rans.compress(s) for s in (literals, codes[0], codes[1], codes[2])]
    for s in streams:
        put_varint(out, len(s))
    return bytes(out) + b"".join(streams) + extra.tobytes()


def decompress(data, size: int, dictionary: bytes = b"") -> bytes:
    data = as_array(data)
    n_literals, pos = get_varint(data, 0)
    count, pos = get_varint(data, pos)
    if n_literals > size or count > size + 1:
        raise CorruptData("damaged block")
    lengths = []
    for _ in range(4):
        n, pos = get_varint(data, pos)
        lengths.append(n)
    streams = []
    for n, want in zip(lengths, (n_literals, count, count, count)):
        if pos + n > len(data):
            raise CorruptData("damaged block")
        streams.append(rans.decompress(data[pos:pos + n], want))
        pos += n
    out, ok = _join(as_array(dictionary), size, streams[0], np.stack(streams[1:]), data[pos:])
    if not ok:
        raise CorruptData("damaged block")
    return out[len(dictionary):].tobytes()
