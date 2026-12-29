"""Burrows-Wheeler transform, move-to-front and adaptive arithmetic coding.

Sort all suffixes and write down the letter before each one. Letters that appear before
similar text land together: before "he " comes mostly "t". Move-to-front turns such runs into
small numbers, mostly 0, which are cheap to code. bzip2 is built on the same idea.
"""
import numpy as np

from . import coder
from .bits import CorruptData, as_array, bit_length
from .jit import fast
from .suffix import suffix_array


@fast
def _last_column(data, sa):
    """The letter before each suffix. Returns it with the row of the full text."""
    out = np.empty(len(data), dtype=np.uint8)
    k = 0
    row = 0
    for i in range(len(sa)):
        if sa[i] == 0:
            row = i
        else:
            out[k] = data[sa[i] - 1]
            k += 1
    return out, row


def transform(data) -> tuple[np.ndarray, int]:
    data = as_array(data)
    return _last_column(data, suffix_array(data))


@fast
def inverse(last, row):
    """Equal letters keep their order between the last and first column, so each row can
    find the row of the letter that came before it."""
    n = len(last)
    start = np.zeros(257, dtype=np.int64)
    for b in last:
        start[int(b) + 1] += 1
    start[0] = 1  # row 0 is the empty suffix
    for c in range(1, 257):
        start[c] += start[c - 1]
    link = np.empty(n + 1, dtype=np.int64)  # next row << 8 | letter
    link[row] = 0
    for i in range(n):
        c = int(last[i])
        link[i if i < row else i + 1] = start[c] << 8 | c
        start[c] += 1
    out = np.empty(n, dtype=np.uint8)
    r = 0
    for i in range(n - 1, -1, -1):
        entry = link[r]
        out[i] = entry & 255
        r = entry >> 8
    return out


@fast
def move_to_front(data):
    recent = np.arange(256).astype(np.uint8)
    out = np.empty(len(data), dtype=np.uint8)
    for i in range(len(data)):
        c = data[i]
        k = 0
        while recent[k] != c:
            k += 1
        out[i] = k
        while k > 0:
            recent[k] = recent[k - 1]
            k -= 1
        recent[0] = c
    return out


@fast
def _bit(state, buf, decoding, bit, quick, slow, k):
    """Codes one bit with the average of a quick learner and a slow learner."""
    p = (quick[k] + slow[k]) >> 1
    if p < 32:
        p = 32
    if decoding:
        bit = coder.decode(state, buf, p)
    else:
        coder.encode(state, buf, bit, p)
    target = 65535 if bit else 0
    quick[k] += (target - quick[k]) >> 4
    slow[k] += (target - slow[k]) >> 7
    return bit


@fast
def _code(data, buf, n, decoding):
    """Codes n letters of the last column. The same loop runs in both directions.

    A letter that repeats the previous one costs one bit-guess, whose context is the length
    of the current run. Otherwise its move-to-front rank is sent as a size class and bits.
    """
    state = coder.new_state(buf, decoding)
    recent = np.arange(256).astype(np.uint8)
    ROOM = 1 << 14
    quick = np.full(ROOM, 32768, dtype=np.int32)
    slow = np.full(ROOM, 32768, dtype=np.int32)
    run = 0
    average = 0  # a moving average of recent rank sizes
    size_before = 0
    for i in range(n):
        rank = 0
        if not decoding:
            while recent[rank] != data[i]:
                rank += 1
        level = min(average >> 4, 7)
        context = min(bit_length(run), 7) * 8 + level
        if _bit(state, buf, decoding, 1 if rank else 0, quick, slow, context):
            size = bit_length(rank)  # 1..8
            base = 64 + (level * 9 + size_before) * 8
            k = 1
            while k < 8:  # unary: is it bigger than k?
                if not _bit(state, buf, decoding, 1 if size > k else 0, quick, slow, base + k):
                    break
                k += 1
            size = k
            node = 1
            for shift in range(size - 2, -1, -1):
                bit = _bit(state, buf, decoding, (rank >> shift) & 1, quick, slow,
                           1024 + (min(level >> 1, 3) << 11) + (size << 7 if size < 8 else 1024) + node)
                node = node << 1 | bit
            rank = node
            size_before = size
            run = 0
        else:
            size_before = 0
            run += 1
        average += ((size_before << 6) - average) >> 3 if rank else -(average >> 3)
        c = recent[rank]
        data[i] = c
        while rank > 0:
            recent[rank] = recent[rank - 1]
            rank -= 1
        recent[0] = c
        if not decoding and state[3] + 64 > len(buf):
            return -1  # not getting smaller
    if not decoding:
        coder.finish(state, buf)
    return state[3]


def compress(data) -> bytes:
    data = as_array(data)
    last, row = transform(data)
    buf = np.empty(len(data) + len(data) // 8 + 1024, dtype=np.uint8)
    size = _code(last, buf, len(last), False)
    if size < 0:
        return b"\0" + data.tobytes()
    return b"\1" + int(row).to_bytes(4, "little") + buf[:size].tobytes()


def decompress(data, size: int) -> bytes:
    data = as_array(data)
    if len(data) and data[0] == 0 and len(data) == size + 1:
        return data[1:].tobytes()
    if len(data) < 9 or data[0] != 1:
        raise CorruptData("damaged BWT block")
    row = int.from_bytes(data[1:5].tobytes(), "little")
    if row > size:
        raise CorruptData("damaged BWT block")
    last = np.empty(size, dtype=np.uint8)
    used = _code(last, data[5:].copy(), size, True)
    if used > len(data):  # it asked for more bytes than there are
        raise CorruptData("damaged BWT block")
    return inverse(last, row).tobytes()
