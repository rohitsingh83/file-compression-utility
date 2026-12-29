"""LZ77: replace a repeat with "go back `offset` bytes and copy `length`".

`parse` returns the text as sequences: copy some literals, then copy one match.
    lits[k], mlen[k], off[k]
The last sequence may have mlen 0, which means literals only.
"""
import numpy as np

from .bits import bit_length, bucket
from .jit import fast

MIN_MATCH = 4
HASH_BITS = 17


@fast
def hash4(data, i, bits):
    v = int(data[i]) | int(data[i + 1]) << 8 | int(data[i + 2]) << 16 | int(data[i + 3]) << 24
    return ((v * 2654435761) & 0xFFFFFFFF) >> (32 - bits)


@fast
def hash3(data, i, bits):
    v = int(data[i]) | int(data[i + 1]) << 8 | int(data[i + 2]) << 16
    return ((v * 2654435761) & 0xFFFFFFFF) >> (32 - bits)


@fast
def match_length(data, a, b, end):
    """How many bytes from a equal the bytes from b (a < b), stopping at end."""
    start = b
    while b < end and data[a] == data[b]:
        a += 1
        b += 1
    return b - start


@fast
def _longest(data, i, end, head, prev, bits, window, depth, nice, max_len, min_match):
    """Walks the chain of earlier places with the same hash and keeps the longest match."""
    best_len, best_off = 0, 0
    end = min(end, i + max_len)
    if i + min_match > end or i + 4 > len(data):
        return 0, 0
    j = head[hash4(data, i, bits) if min_match == 4 else hash3(data, i, bits)]
    while j >= 0 and i - j <= window and depth > 0:
        # Only a match that also agrees one byte further can beat the best one.
        if i + best_len < end and data[j + best_len] == data[i + best_len]:
            n = match_length(data, j, i, end)
            if n > best_len:
                best_len, best_off = n, i - j
                if n >= nice or i + n >= end:
                    break
        j = prev[j]
        depth -= 1
    if best_len < min_match:
        return 0, 0
    return best_len, best_off


@fast
def _insert(data, i, head, prev, bits, min_match):
    if i + 4 <= len(data):
        h = hash4(data, i, bits) if min_match == 4 else hash3(data, i, bits)
        prev[i] = head[h]
        head[h] = i


@fast
def parse(data, start, window, depth, nice, max_len, lazy, min_match):
    """Takes the longest match at each place, unless the next place has a longer one.

    data[:start] is history (a dictionary): matches may point into it, but it is not coded.
    """
    n = len(data)
    bits = max(8, min(HASH_BITS, bit_length(n)))
    head = np.full(1 << bits, -1, dtype=np.int32)
    prev = np.full(n, -1, dtype=np.int32)
    for i in range(start):
        _insert(data, i, head, prev, bits, min_match)
    room = (n - start) // min_match + 2
    lits = np.zeros(room, dtype=np.int32)
    mlen = np.zeros(room, dtype=np.int32)
    off = np.zeros(room, dtype=np.int32)
    count = 0
    i = anchor = start
    misses = 0
    while i < n:
        length, offset = _longest(
            data, i, n, head, prev, bits, window, depth, nice, max_len, min_match)
        _insert(data, i, head, prev, bits, min_match)
        if not length:
            misses += 1
            i += 1 if lazy else 1 + (misses >> 5)  # in a hurry, skip through dull stretches
            continue
        misses = 0
        while lazy and length < nice and i + 1 < n:
            length2, offset2 = _longest(
                data, i + 1, n, head, prev, bits, window, depth, nice, max_len, min_match)
            if length2 <= length:
                break
            i += 1
            _insert(data, i, head, prev, bits, min_match)
            length, offset = length2, offset2
        lits[count], mlen[count], off[count] = i - anchor, length, offset
        count += 1
        for k in range(i + 1, i + length):
            _insert(data, k, head, prev, bits, min_match)
        i += length
        anchor = i
    if anchor < n:
        lits[count] = n - anchor
        count += 1
    return lits[:count].copy(), mlen[:count].copy(), off[:count].copy()


@fast
def offset_bucket(offset, last):
    """Codes 0 = the same offset as last time, else 1 + the size bucket of the offset."""
    if offset == last:
        return 0, 0, 0
    code, extra, bits = bucket(offset)
    return code + 1, extra, bits


@fast
def _prices(counts, floor):
    total = counts.sum() + len(counts)
    return np.minimum(floor, np.log2(total / (counts + 1.0))).astype(np.float32)


@fast
def _learn_prices(data, start, lits, mlen, off):
    """What each literal, length and offset cost in bits, judged from an earlier parse."""
    lit_count = np.zeros(256, dtype=np.int64)
    len_count = np.zeros(80, dtype=np.int64)
    off_count = np.zeros(80, dtype=np.int64)
    i = start
    last = 0
    for k in range(len(lits)):
        for j in range(i, i + lits[k]):
            lit_count[data[j]] += 1
        i += lits[k] + mlen[k]
        if mlen[k]:
            len_count[bucket(mlen[k] - MIN_MATCH)[0]] += 1
            off_count[offset_bucket(off[k], last)[0]] += 1
            last = off[k]
    return _prices(lit_count, 14.0), _prices(len_count, 14.0), _prices(off_count, 14.0)


@fast
def _cheapest_path(data, start, window, depth, nice, lit_price, len_price, off_price):
    """Shortest path over the bytes, solved with dynamic programming.

    Each position is a node. A literal is an edge to the next node and a match of length L
    is an edge to the node L further on. Edges are weighted in bits. All edges point
    forward, so one left-to-right pass finds the cheapest way to reach every node.
    """
    n = len(data)
    bits = max(8, min(HASH_BITS, bit_length(n)))
    head = np.full(1 << bits, -1, dtype=np.int32)
    prev = np.full(n, -1, dtype=np.int32)
    for i in range(start):
        _insert(data, i, head, prev, bits, MIN_MATCH)
    cost = np.full(n + 1, np.float32(1e30), dtype=np.float32)
    step = np.zeros(n + 1, dtype=np.int32)  # length of the edge that reached this node
    came = np.zeros(n + 1, dtype=np.int32)  # its offset, or 0 for a literal
    last = np.zeros(n + 1, dtype=np.int32)  # the last offset used on the way here
    cost[start] = 0
    # Reading a token costs about this much on top: the literal-run length of a sequence.
    token = np.float32(2.0)
    short = np.zeros(257, dtype=np.float32)  # the price of every length up to 256
    for m in range(MIN_MATCH, 257):
        code, _, extra = bucket(m - MIN_MATCH)
        short[m] = len_price[code] + extra
    skip_until = 0
    for i in range(start, n):
        if step[i]:
            last[i] = came[i] if came[i] else last[i - 1]
        here = cost[i]
        c = here + lit_price[data[i]]
        if c < cost[i + 1]:
            cost[i + 1], step[i + 1], came[i + 1] = c, 1, 0
        if i < skip_until or i + 4 > n:
            _insert(data, i, head, prev, bits, MIN_MATCH)
            continue
        # The most recent offset is the cheapest to name, so always try it.
        r = last[i]
        if r and i - r >= 0:
            length = match_length(data, i - r, i, n)
            if length >= MIN_MATCH:
                base = here + token + off_price[0]
                for m in range(MIN_MATCH, min(length, 64) + 1):
                    c = base + short[m]
                    if c < cost[i + m]:
                        cost[i + m], step[i + m], came[i + m] = c, m, r
                if length > 64:
                    code, _, extra = bucket(length - MIN_MATCH)
                    c = base + len_price[code] + extra
                    if c < cost[i + length]:
                        cost[i + length], step[i + length], came[i + length] = c, length, r
        longest = MIN_MATCH - 1
        j = head[hash4(data, i, bits)]
        tries = depth
        while j >= 0 and i - j <= window and tries > 0:
            if i + longest < n and data[j + longest] == data[i + longest]:
                length = match_length(data, j, i, n)
                if length > longest:
                    code, _, extra = bucket(i - j)
                    base = here + token + off_price[code + 1] + extra
                    for m in range(longest + 1, min(length, 256) + 1):
                        c = base + short[m]
                        if c < cost[i + m]:
                            cost[i + m], step[i + m], came[i + m] = c, m, i - j
                    if length > 256:
                        code, _, extra = bucket(length - MIN_MATCH)
                        c = base + len_price[code] + extra
                        if c < cost[i + length]:
                            cost[i + length], step[i + length], came[i + length] = c, length, i - j
                    longest = length
                    if length >= nice or i + length >= n:
                        if length >= nice:
                            skip_until = i + length  # a long match is taken whole
                        break
            j = prev[j]
            tries -= 1
        _insert(data, i, head, prev, bits, MIN_MATCH)

    # Walk back from the end to read off the path, then turn it around.
    room = (n - start) // MIN_MATCH + 2
    lits = np.zeros(room, dtype=np.int32)
    mlen = np.zeros(room, dtype=np.int32)
    off = np.zeros(room, dtype=np.int32)
    count = 0
    i = n
    if i > start and came[i] == 0:
        count = 1
    while i > start:
        if came[i] == 0:
            lits[count - 1] += 1
        else:
            mlen[count], off[count] = step[i], came[i]
            count += 1
        i -= step[i]
    return lits[:count][::-1].copy(), mlen[:count][::-1].copy(), off[:count][::-1].copy()


@fast
def parse_optimal(data, start, window, depth, nice, rounds):
    """The cheapest parse. Prices depend on the parse, so start greedy and repeat."""
    lits, mlen, off = parse(data, start, window, 16, nice, 1 << 30, True, MIN_MATCH)
    for _ in range(rounds):
        a, b, c = _learn_prices(data, start, lits, mlen, off)
        lits, mlen, off = _cheapest_path(data, start, window, depth, nice, a, b, c)
    return lits, mlen, off
