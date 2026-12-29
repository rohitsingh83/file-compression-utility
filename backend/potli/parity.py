"""Repairs damage with spare pieces, using XOR.

The packed data is cut into shards. Shard i belongs to stripe i % P, and each stripe stores
one spare: the XOR of its shards. If one shard of a stripe is lost, the XOR of the others and
the spare gives it back. Neighbours are in different stripes, so a scratch across up to P
shards in a row can be repaired.
"""
import numpy as np

from .bits import as_array, crc32

STRIPE = 16  # one spare for up to 16 shards: about 6% extra


def layout(size: int) -> tuple[int, int]:
    """(shard size, number of stripes) for this much data."""
    shard = max(64, min(65536, size // 256 + 1))
    shards = -(-size // shard)
    return shard, -(-shards // STRIPE)


def protect(data) -> tuple[bytes, list[int]]:
    """Returns the spare pieces and a checksum for every shard and every spare."""
    data = as_array(data)
    shard, stripes = layout(len(data))
    spare = np.zeros((stripes, shard), dtype=np.uint8)
    sums = []
    for i, at in enumerate(range(0, len(data), shard)):
        piece = data[at:at + shard]
        spare[i % stripes, :len(piece)] ^= piece
        sums.append(crc32(piece))
    sums += [crc32(row) for row in spare]
    return spare.tobytes(), sums


def repair(data: bytearray, spare: bytes, sums: list[int]) -> tuple[int, int]:
    """Fixes `data` in place. Returns (shards that were damaged, shards that were fixed)."""
    size = len(data)
    shard, stripes = layout(size)
    view = np.frombuffer(data, dtype=np.uint8)
    pieces = [view[at:at + shard] for at in range(0, size, shard)]
    spares = np.frombuffer(spare, dtype=np.uint8).reshape(stripes, shard)
    bad = [i for i, piece in enumerate(pieces) if crc32(piece) != sums[i]]
    fixed = 0
    for i in bad:
        s = i % stripes
        if crc32(spares[s]) != sums[len(pieces) + s] or any(j != i and j % stripes == s for j in bad):
            continue  # two losses in one stripe: one equation, two unknowns
        lost = spares[s].copy()
        for j in range(s, len(pieces), stripes):
            if j != i:
                lost[:len(pieces[j])] ^= pieces[j]
        if crc32(lost[:len(pieces[i])]) == sums[i]:
            pieces[i][:] = lost[:len(pieces[i])]
            fixed += 1
    return len(bad), fixed
