"""A binary min-heap kept in arrays: keys[1..size] with a value beside each key.

The parent of slot i is slot i // 2, so no pointers are needed. Ties are broken by the
value, which makes every Huffman tree built from the same counts identical.
"""
from .jit import fast


@fast
def _before(keys, vals, a, b):
    return keys[a] < keys[b] or (keys[a] == keys[b] and vals[a] < vals[b])


@fast
def push(keys, vals, size, key, val):
    """Adds an entry and returns the new size."""
    size += 1
    keys[size], vals[size] = key, val
    i = size
    while i > 1 and _before(keys, vals, i, i >> 1):
        p = i >> 1
        keys[i], keys[p] = keys[p], keys[i]
        vals[i], vals[p] = vals[p], vals[i]
        i = p
    return size


@fast
def pop(keys, vals, size):
    """Removes the smallest entry. Returns (key, value, new size)."""
    key, val = keys[1], vals[1]
    keys[1], vals[1] = keys[size], vals[size]
    size -= 1
    i = 1
    while True:
        child = 2 * i
        if child > size:
            break
        if child < size and _before(keys, vals, child + 1, child):
            child += 1
        if not _before(keys, vals, child, i):
            break
        keys[i], keys[child] = keys[child], keys[i]
        vals[i], vals[child] = vals[child], vals[i]
        i = child
    return key, val, size
