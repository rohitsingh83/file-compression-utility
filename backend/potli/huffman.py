"""Huffman coding: code lengths, a length limit, and canonical codes."""
import numpy as np

from .heap import pop, push
from .jit import fast


@fast
def tree(counts):
    """Joins the two rarest nodes until one is left.

    Returns (parent, root). Leaves are 0..n-1 and joined nodes follow. Unused leaves have
    parent -1.
    """
    n = len(counts)
    keys = np.zeros(2 * n + 2, dtype=np.int64)
    vals = np.zeros(2 * n + 2, dtype=np.int64)
    parent = np.full(2 * n + 1, -1, dtype=np.int64)
    size = 0
    for s in range(n):
        if counts[s]:
            size = push(keys, vals, size, counts[s], s)
    node = n
    while size > 1:
        a_key, a, size = pop(keys, vals, size)
        b_key, b, size = pop(keys, vals, size)
        parent[a] = parent[b] = node
        size = push(keys, vals, size, a_key + b_key, node)
        node += 1
    return parent, node - 1


@fast
def _tree_lengths(counts):
    parent, root = tree(counts)
    n = len(counts)
    depth = np.zeros(len(parent), dtype=np.int64)
    # A parent always has a larger number than its children, so walk down from the root.
    for v in range(root, -1, -1):
        if parent[v] >= 0:
            depth[v] = depth[parent[v]] + 1
    return depth[:n]


@fast
def _package_merge(counts, limit):
    """The best code lengths when no code may be longer than `limit` bits.

    Think of a symbol as coins of value 1/2, 1/4, ... 1/2**limit, each costing the symbol's
    count. The cheapest set of coins worth n - 1 gives the lengths: a symbol's length is the
    number of its coins that were chosen. Coins of one size are paired into packages and
    merged with the coins of the next size.
    """
    n = len(counts)
    order = np.argsort(counts, kind="mergesort")
    order = order[counts[order] > 0]
    m = len(order)
    weight = np.zeros((limit, 2 * m), dtype=np.int64)
    symbol = np.full((limit, 2 * m), -1, dtype=np.int64)  # -1 marks a package
    size = np.zeros(limit, dtype=np.int64)
    for level in range(limit):
        packages = size[level - 1] // 2 if level else 0
        i = j = k = 0
        while i < m or j < packages:
            pair = weight[level - 1, 2 * j] + weight[level - 1, 2 * j + 1] if j < packages else 0
            if j >= packages or (i < m and counts[order[i]] <= pair):
                weight[level, k] = counts[order[i]]
                symbol[level, k] = order[i]
                i += 1
            else:
                weight[level, k] = pair
                j += 1
            k += 1
        size[level] = k
    lengths = np.zeros(n, dtype=np.int64)
    take = 2 * m - 2
    for level in range(limit - 1, -1, -1):
        packages = 0
        for k in range(take):
            if symbol[level, k] >= 0:
                lengths[symbol[level, k]] += 1
            else:
                packages += 1
        take = 2 * packages
    return lengths


@fast
def code_lengths(counts, limit):
    """How many bits each symbol should get. Unused symbols get 0."""
    used = 0
    for c in counts:
        used += c > 0
    if used < 2:
        return (counts > 0).astype(np.int64)
    lengths = _tree_lengths(counts)
    if lengths.max() > limit:
        lengths = _package_merge(counts, limit)
    return lengths


@fast
def canonical(lengths, limit):
    """Codes in order of (length, symbol), so the lengths alone describe the whole code."""
    per_length = np.zeros(limit + 2, dtype=np.int64)
    for n in lengths:
        per_length[n] += 1
    per_length[0] = 0
    start = np.zeros(limit + 2, dtype=np.int64)
    for n in range(1, limit + 1):
        start[n + 1] = (start[n] + per_length[n]) << 1
    codes = np.zeros(len(lengths), dtype=np.int64)
    for s in range(len(lengths)):
        if lengths[s]:
            codes[s] = start[lengths[s]]
            start[lengths[s]] += 1
    return codes


@fast
def reverse_bits(value, width):
    out = 0
    for _ in range(width):
        out = out << 1 | value & 1
        value >>= 1
    return out


@fast
def decode_table(lengths, limit):
    """table[next `limit` bits] = symbol << 4 | length, for a stream read low bit first.

    Returns an empty table if the lengths claim more codes than can exist.
    """
    space = 0
    for n in lengths:
        if n:
            space += 1 << (limit - n)
    if space > 1 << limit:
        return np.zeros(0, dtype=np.int64)
    table = np.zeros(1 << limit, dtype=np.int64)
    codes = canonical(lengths, limit)
    for s in range(len(lengths)):
        n = lengths[s]
        if n:
            i = reverse_bits(codes[s], n)
            while i < 1 << limit:
                table[i] = s << 4 | n
                i += 1 << n
    return table
