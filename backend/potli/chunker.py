"""Cuts data into pieces at places chosen by the content itself, to find repeated parts.

If pieces had a fixed size, one byte inserted at the start would shift every cut, and no
piece would match the old version. Here a rolling hash of the last 64 bytes decides: cut
where its top 13 bits are zero. After an insertion the same bytes give the same cuts again.
"""
import numpy as np

from .bits import as_array
from .jit import fast

SMALLEST, AVERAGE_BITS, LARGEST = 2048, 13, 65536
GEAR = np.random.Generator(np.random.PCG64(2026)).integers(0, 1 << 62, 256, dtype=np.int64)


@fast
def _cuts(data, gear, smallest, average_bits, largest):
    n = len(data)
    out = np.empty(n // smallest + 2, dtype=np.int64)
    count = 0
    start = 0
    keep = (1 << 62) - 1
    zone = ((1 << average_bits) - 1) << (62 - average_bits)
    while start < n:
        h = 0
        i = min(n, start + smallest - 64) if n - start > smallest else n
        end = min(n, start + largest)
        while i < end:
            # Shifting left pushes a byte's effect out after 62 steps, so the window rolls.
            h = ((h << 1) + gear[data[i]]) & keep
            i += 1
            if h & zone == 0 and i - start >= smallest:
                break
        out[count] = i
        count += 1
        start = i
    return out[:count].copy()


def cuts(data) -> np.ndarray:
    """The end position of every piece."""
    return _cuts(as_array(data), GEAR, SMALLEST, AVERAGE_BITS, LARGEST)
