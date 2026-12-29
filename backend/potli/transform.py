"""Reversible rewrites that make data easier to compress. They do not shrink it themselves.

delta     numbers that change slowly become small differences (sound, pictures, sensors)
columns   a table is stored column by column, and whole-number columns as differences
"""
import re

import numpy as np

from .bits import CorruptData, as_array, get_varint, put_varint
from .jit import fast

MAX_COLUMNS = 512
_INTEGER = re.compile(rb"(?:0|-?[1-9][0-9]{0,16})\Z")


@fast
def _delta(data, stride, width):
    """Subtracts the number `stride` bytes earlier. Then all first bytes of the numbers are
    written together, then all second bytes, because each kind behaves differently."""
    n = len(data)
    out = np.empty(n, dtype=np.uint8)
    if width == 1:
        for i in range(n):
            out[i] = int(data[i]) - (int(data[i - stride]) if i >= stride else 0) & 255
        return out
    half = n // 2
    for k in range(half):
        i = 2 * k
        v = int(data[i]) | int(data[i + 1]) << 8
        if i >= stride:
            v -= int(data[i - stride]) | int(data[i - stride + 1]) << 8
        v = (v << 1 ^ -((v >> 15) & 1)) & 0xFFFF  # the sign moves to the lowest bit
        out[k], out[half + k] = v & 255, v >> 8
    if n & 1:
        out[n - 1] = data[n - 1]
    return out


@fast
def _undo_delta(data, stride, width):
    n = len(data)
    out = np.empty(n, dtype=np.uint8)
    if width == 1:
        for i in range(n):
            out[i] = int(data[i]) + (int(out[i - stride]) if i >= stride else 0) & 255
        return out
    half = n // 2
    for k in range(half):
        i = 2 * k
        v = int(data[k]) | int(data[half + k]) << 8
        v = v >> 1 ^ -(v & 1)
        if i >= stride:
            v += int(out[i - stride]) | int(out[i - stride + 1]) << 8
        out[i], out[i + 1] = v & 255, (v >> 8) & 255
    if n & 1:
        out[n - 1] = data[n - 1]
    return out


def delta(data, stride: int, width: int) -> bytes:
    return bytes([width]) + stride.to_bytes(2, "little") + _delta(as_array(data), stride, width).tobytes()


def undo_delta(data) -> bytes:
    data = as_array(data)
    if len(data) < 3:
        raise CorruptData("damaged delta block")
    width, stride = int(data[0]), int(data[1]) | int(data[2]) << 8
    if width not in (1, 2) or stride < width or (width == 2 and stride & 1):
        raise CorruptData("damaged delta block")
    return _undo_delta(data[3:], stride, width).tobytes()


def _differences(column: list[bytes]) -> bytes | None:
    """The first number, then the change from row to row. None if any cell is not a number."""
    if len(column) < 3 or not all(map(_INTEGER.match, column)):
        return None
    numbers = list(map(int, column))
    steps = [numbers[0], *(b - a for a, b in zip(numbers, numbers[1:]))]
    coded = b"\n".join(b"%d" % s for s in steps)
    # Random numbers do not get simpler, so keep the differences only when they are shorter.
    return coded if len(coded) < 0.8 * sum(map(len, column)) + len(column) else None


def columns(data, separator: int) -> bytes | None:
    """Turns rows into columns. Returns None if the rows do not all have the same shape.

    A block may begin or end in the middle of a row. Those two pieces are kept as they are.
    """
    data = bytes(data)
    first, last = data.find(b"\n"), data.rfind(b"\n")
    if last <= first:
        return None
    sep = bytes([separator])
    rows = data[first + 1:last].split(b"\n")
    width = rows[0].count(sep) + 1
    if not 2 <= width <= MAX_COLUMNS or len(rows) < 4:
        return None
    cells = [row.split(sep) for row in rows]
    if any(len(row) != width for row in cells):
        return None
    out = bytearray([separator])
    for number in (first, len(data) - last - 1, width):
        put_varint(out, number)
    parts = []
    for column in zip(*cells):
        steps = _differences(column)
        part = b"\n".join(column) if steps is None else steps
        put_varint(out, len(part) << 1 | (steps is not None))
        parts.append(part)
    return bytes(out) + data[:first] + data[last + 1:] + b"".join(p + b"\n" for p in parts)


def undo_columns(data) -> bytes:
    data = bytes(data)
    if not data:
        raise CorruptData("damaged table block")
    sep = data[:1]
    head, pos = get_varint(data, 1)
    tail, pos = get_varint(data, pos)
    width, pos = get_varint(data, pos)
    if not 2 <= width <= MAX_COLUMNS:
        raise CorruptData("damaged table block")
    sizes = []
    for _ in range(width):
        size, pos = get_varint(data, pos)
        sizes.append(size)
    start, pos = data[pos:pos + head], pos + head
    end, pos = data[pos:pos + tail], pos + tail
    table = []
    for size in sizes:
        column = data[pos:pos + (size >> 1)].split(b"\n")
        pos += (size >> 1) + 1
        if size & 1:
            total, column_out = 0, []
            try:
                for step in column:
                    total += int(step)
                    column_out.append(b"%d" % total)
            except ValueError as error:
                raise CorruptData("damaged table block") from error
            column = column_out
        table.append(column)
    if pos != len(data) or len({len(c) for c in table}) != 1:
        raise CorruptData("damaged table block")
    return start + b"\n" + b"\n".join(map(sep.join, zip(*table))) + b"\n" + end
