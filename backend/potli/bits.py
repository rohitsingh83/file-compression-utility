"""Small helpers for numbers, bits and byte arrays."""
import numpy as np

from .jit import fast


class CorruptData(ValueError):
    """The compressed bytes cannot be decoded."""


def as_array(data) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data
    return np.frombuffer(data, dtype=np.uint8)


@fast
def bit_length(value):
    n = 0
    while value:
        value >>= 1
        n += 1
    return n


@fast
def bucket(value):
    """Splits a number into (code, extra bits, how many extra bits).

    Small numbers get a code each. Larger ones share a code and spell out the difference,
    so 60 codes cover any number up to 2**38.
    """
    if value < 16:
        return value, 0, 0
    top = bit_length(value) - 1
    half = (value >> (top - 1)) & 1
    return 16 + (top - 4) * 2 + half, value & ((1 << (top - 1)) - 1), top - 1


@fast
def unbucket(code):
    """The smallest number with this code, and how many extra bits follow."""
    if code < 16:
        return code, 0
    top = 4 + ((code - 16) >> 1)
    half = (code - 16) & 1
    return (1 << top) | (half << (top - 1)), top - 1


def put_varint(out: bytearray, value: int) -> None:
    while value >= 128:
        out.append(value & 127 | 128)
        value >>= 7
    out.append(value)


def get_varint(data, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= len(data) or shift > 56:
            raise CorruptData("a number is cut short")
        byte = int(data[pos])
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7


def _crc_tables() -> np.ndarray:
    table = np.zeros((8, 256), dtype=np.int64)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0xEDB88320 if c & 1 else c >> 1
        table[0, i] = c
    for i in range(256):
        for k in range(1, 8):
            previous = int(table[k - 1, i])
            table[k, i] = (previous >> 8) ^ int(table[0, previous & 255])
    return table


_CRC = _crc_tables()


@fast
def _crc32(data, table):
    c = 0xFFFFFFFF
    n = len(data)
    i = 0
    while i + 8 <= n:  # eight bytes per step, with one table for each
        low = c ^ (int(data[i]) | int(data[i + 1]) << 8
                   | int(data[i + 2]) << 16 | int(data[i + 3]) << 24)
        c = (
            table[7, low & 255] ^ table[6, (low >> 8) & 255]
            ^ table[5, (low >> 16) & 255] ^ table[4, (low >> 24) & 255]
            ^ table[3, data[i + 4]] ^ table[2, data[i + 5]]
            ^ table[1, data[i + 6]] ^ table[0, data[i + 7]]
        )
        i += 8
    while i < n:
        c = table[0, (c ^ int(data[i])) & 255] ^ (c >> 8)
        i += 1
    return c ^ 0xFFFFFFFF


def crc32(data) -> int:
    return int(_crc32(as_array(data), _CRC))
