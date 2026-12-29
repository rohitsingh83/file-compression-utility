"""Trains a dictionary: text that a sender and a receiver both keep, for small messages.

A single short message has nothing earlier to copy from. With a shared dictionary, matches
can point into text that most messages contain.
"""
import numpy as np

from .bits import as_array
from .jit import fast

PIECE = 8  # count how often each run of 8 bytes appears
SEGMENT = 48  # the dictionary is built from segments of this length
TABLE_BITS = 20


@fast
def _slot(data, i, table_bits):
    h = 0
    for k in range(PIECE):
        h = (h * 0x01000193 + int(data[i + k]) + 1) & 0xFFFFFFFF
    return ((h * 2654435761) & 0xFFFFFFFF) >> (32 - table_bits)


@fast
def _pick(data, message, size, table_bits):
    """Greedy cover: again and again take the segment with the most value not yet covered."""
    n = len(data)
    count = np.zeros(1 << table_bits, dtype=np.int64)
    seen_in = np.full(1 << table_bits, -1, dtype=np.int64)
    slot = np.zeros(max(0, n - PIECE + 1), dtype=np.int64)
    for i in range(len(slot)):
        h = slot[i] = _slot(data, i, table_bits)
        if seen_in[h] != message[i]:  # count messages, not repeats inside one message
            seen_in[h] = message[i]
            count[h] += 1
    for h in range(len(count)):
        if count[h] < 2:
            count[h] = 0
    rounds = max(1, size // SEGMENT)
    span = max(SEGMENT, len(slot) // rounds)
    starts = []
    width = SEGMENT - PIECE + 1
    failures = at = 0
    while len(starts) < rounds and failures < 2 * len(slot) // span + 2:
        best = best_at = 0
        first = at
        last = min(len(slot), at + span)
        total = 0
        for i in range(first, last):  # a sliding window keeps the sum of its pieces
            total += count[slot[i]]
            if i - first >= width:
                total -= count[slot[i - width]]
            if i - first >= width - 1 and total > best:
                best, best_at = total, i - width + 1
        if best > 0:
            starts.append(best_at)
            for i in range(best_at, best_at + width):
                count[slot[i]] = 0  # covered: worth nothing the second time
            failures = 0
        else:
            failures += 1
        at = last if last < len(slot) else 0
    return starts


def train(messages: list[bytes], size: int = 16384) -> bytes:
    """Returns at most `size` bytes. The most valuable text goes last, closest to the message."""
    joined = as_array(b"".join(messages))
    if len(joined) < SEGMENT:
        return b""
    owner = np.repeat(np.arange(len(messages)), [len(m) for m in messages])
    starts = _pick(joined, owner, size, TABLE_BITS)
    return b"".join(joined[s:s + SEGMENT].tobytes() for s in reversed(starts))[-size:]
