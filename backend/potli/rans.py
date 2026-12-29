"""rANS: an entropy coder that can spend a fraction of a bit on a symbol.

Huffman must give every symbol a whole number of bits, so a symbol with probability 0.9
still costs 1 bit instead of 0.15. rANS keeps one big number x. Coding symbol s with
frequency f out of M turns x into roughly x * M / f, which adds log2(M / f) bits.
It works like a stack: the last symbol coded is the first one decoded, so the encoder
runs backwards.
"""
import numpy as np

from .bits import CorruptData, bit_length
from .jit import fast

PRECISION = 12
TOTAL = 1 << PRECISION
LOW = 1 << 16  # x stays in [LOW, LOW << 16), and moves 16 bits at a time
LANES = 4  # four numbers take turns, so the processor can work on them side by side


@fast
def _normalise(counts):
    """Scales counts to add up to TOTAL, and keeps every used symbol at 1 or more."""
    total = counts.sum()
    freq = np.zeros(256, dtype=np.int64)
    for s in range(256):
        if counts[s]:
            freq[s] = max(1, (counts[s] * TOTAL + total // 2) // total)
    gap = TOTAL - freq.sum()
    while gap != 0:
        # Give or take one where it changes the total size the least.
        best, best_cost = -1, 1e300
        step = 1 if gap > 0 else -1
        for s in range(256):
            if freq[s] and freq[s] + step >= 1:
                cost = counts[s] * (np.log2(freq[s]) - np.log2(freq[s] + step))
                if cost < best_cost:
                    best, best_cost = s, cost
        freq[best] += step
        gap -= step
    return freq


@fast
def _put_nibble(out, at, value):
    if at & 1:
        out[at >> 1] |= value << 4
    else:
        out[at >> 1] = value
    return at + 1


@fast
def _write_freq(freq, out):
    """Per symbol: a nibble with the bit length, then the bits. 0 = a run of unused ones."""
    at = s = 0
    while s < 256:
        if freq[s] == 0:
            run = 0
            while s + 1 + run < 256 and run < 15 and freq[s + 1 + run] == 0:
                run += 1
            at = _put_nibble(out, at, 0)
            at = _put_nibble(out, at, run)
            s += run + 1
            continue
        n = bit_length(freq[s])
        at = _put_nibble(out, at, n)
        rest = freq[s] - (1 << (n - 1))
        n -= 1
        while n > 0:
            at = _put_nibble(out, at, rest & 15)
            rest >>= 4
            n -= 4
        s += 1
    return (at + 1) >> 1


@fast
def _read_freq(src, freq):
    """Returns the number of bytes read, or -1 if the table is damaged."""
    at = s = 0
    end = 2 * len(src)
    while s < 256:
        if at + 5 > end + 4 or at >= end:
            return -1
        n = (int(src[at >> 1]) >> (4 * (at & 1))) & 15
        at += 1
        if n == 0:
            if at >= end:
                return -1
            s += 1 + ((int(src[at >> 1]) >> (4 * (at & 1))) & 15)
            at += 1
            continue
        n -= 1
        value = 1 << n
        shift = 0
        while n > 0:
            if at >= end:
                return -1
            value += ((int(src[at >> 1]) >> (4 * (at & 1))) & 15) << shift
            at += 1
            shift += 4
            n -= 4
        freq[s] = value
        s += 1
    if s != 256 or freq.sum() != TOTAL:
        return -1
    return (at + 1) >> 1


@fast
def _encode(data):
    n = len(data)
    counts = np.zeros(256, dtype=np.int64)
    for b in data:
        counts[b] += 1
    freq = _normalise(counts)
    start = np.zeros(257, dtype=np.int64)
    for s in range(256):
        start[s + 1] = start[s] + freq[s]
    head = np.zeros(1024, dtype=np.uint8)
    head_size = _write_freq(freq, head)
    words = np.zeros(n + 2 * LANES + 8, dtype=np.uint16)
    w = len(words)  # filled from the back, because decoding runs the other way
    x = np.full(LANES, LOW, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        s = data[i]
        lane = i & (LANES - 1)
        v = x[lane]
        if v >= freq[s] << 20:  # would overflow 32 bits: move the low 16 bits out first
            w -= 1
            words[w] = v & 0xFFFF
            v >>= 16
        x[lane] = (v // freq[s] << PRECISION) + v % freq[s] + start[s]
    for lane in range(LANES - 1, -1, -1):
        w -= 2
        words[w], words[w + 1] = x[lane] & 0xFFFF, x[lane] >> 16
    out = np.empty(head_size + 2 * (len(words) - w), dtype=np.uint8)
    out[:head_size] = head[:head_size]
    o = head_size
    for k in range(w, len(words)):
        out[o], out[o + 1] = words[k] & 255, words[k] >> 8
        o += 2
    return out


@fast
def _decode(src, n):
    out = np.empty(n, dtype=np.uint8)
    freq = np.zeros(256, dtype=np.int64)
    p = _read_freq(src, freq)
    if p < 0 or p + 4 * LANES > len(src):
        return out, False
    symbol = np.empty(TOTAL, dtype=np.uint8)  # which symbol owns each slot of 0..TOTAL-1
    start = np.zeros(257, dtype=np.int64)
    for s in range(256):
        start[s + 1] = start[s] + freq[s]
        symbol[start[s]:start[s + 1]] = s
    x = np.zeros(LANES, dtype=np.int64)
    for lane in range(LANES):
        x[lane] = int(src[p]) | int(src[p + 1]) << 8 | int(src[p + 2]) << 16 | int(src[p + 3]) << 24
        p += 4
    for i in range(n):
        lane = i & (LANES - 1)
        v = x[lane]
        slot = v & (TOTAL - 1)
        s = symbol[slot]
        out[i] = s
        v = freq[s] * (v >> PRECISION) + slot - start[s]
        if v < LOW:
            if p + 2 > len(src):
                return out, False
            v = v << 16 | int(src[p]) | int(src[p + 1]) << 8
            p += 2
        x[lane] = v
    for lane in range(LANES):
        if x[lane] != LOW:  # the encoder began here, so this checks the whole stream
            return out, False
    return out, p == len(src)


def compress(data: np.ndarray) -> bytes:
    """First byte: 0 = stored, 1 = rANS, 2 = one byte repeated."""
    if len(data) == 0:
        return b"\0"
    if data.min() == data.max():
        return b"\2" + bytes([data[0]])
    if len(data) >= 24:
        body = _encode(data).tobytes()
        if len(body) < len(data):
            return b"\1" + body
    return b"\0" + data.tobytes()


def decompress(src: np.ndarray, n: int) -> np.ndarray:
    if len(src) == 0:
        raise CorruptData("damaged rANS stream")
    kind, body = src[0], src[1:]
    if kind == 0 and len(body) == n:
        return body
    if kind == 2 and len(body) == 1:
        return np.full(n, body[0], dtype=np.uint8)
    if kind == 1:
        out, ok = _decode(body, n)
        if ok:
            return out
    raise CorruptData("damaged rANS stream")
