"""Binary arithmetic coding: turns yes/no guesses into bits.

The coder holds an interval [low, high] of 32-bit numbers. Each bit cuts it in two, in
proportion to the guess, and keeps one part. A good guess keeps nearly everything and costs
almost nothing. When the first byte of low and high agree, that byte is final and moves out.
"""
import numpy as np

from .jit import fast


def _stretch_table() -> np.ndarray:
    """stretch(p) = ln(p / (1 - p)) for 4096 values of p, scaled by 256 and rounded."""
    p = (np.arange(4096) + 0.5) / 4096
    return np.clip(np.round(np.log(p / (1 - p)) * 256), -2047, 2047).astype(np.int32)


def _squash_table() -> np.ndarray:
    """The inverse: squash(x) = 1 / (1 + e**-x) as a 16-bit number, for x in -2047..2047."""
    x = (np.arange(4096) - 2048) / 256
    return np.clip(np.round(65536 / (1 + np.exp(-x))), 24, 65536 - 24).astype(np.int32)


# Both sides must make exactly the same guesses, so everything after this point uses
# integers. Rounding of decimals can differ between two computers.
STRETCH = _stretch_table()
SQUASH = _squash_table()


@fast
def new_state(src, decoding):
    """[low, high, code, position]"""
    state = np.zeros(4, dtype=np.int64)
    state[1] = 0xFFFFFFFF
    if decoding:
        for _ in range(4):
            state[2] = state[2] << 8 | (int(src[state[3]]) if state[3] < len(src) else 0)
            state[3] += 1
    return state


@fast
def split(state, p):
    """The last number of the "1" part, when p / 65536 is the chance of a 1."""
    return state[0] + (((state[1] - state[0]) * p) >> 16)


@fast
def encode(state, out, bit, p):
    middle = split(state, p)
    if bit:
        state[1] = middle
    else:
        state[0] = middle + 1
    while (state[0] ^ state[1]) & 0xFF000000 == 0:
        out[state[3]] = state[1] >> 24
        state[3] += 1
        state[0] = (state[0] << 8) & 0xFFFFFFFF
        state[1] = (state[1] << 8) & 0xFFFFFFFF | 255


@fast
def decode(state, src, p):
    middle = split(state, p)
    bit = 1 if state[2] <= middle else 0
    if bit:
        state[1] = middle
    else:
        state[0] = middle + 1
    while (state[0] ^ state[1]) & 0xFF000000 == 0:
        state[0] = (state[0] << 8) & 0xFFFFFFFF
        state[1] = (state[1] << 8) & 0xFFFFFFFF | 255
        byte = int(src[state[3]]) if state[3] < len(src) else 0
        state[2] = (state[2] << 8) & 0xFFFFFFFF | byte
        state[3] += 1
    return bit


@fast
def finish(state, out):
    """Writes enough of `low` to land inside the last interval."""
    for shift in (24, 16, 8, 0):
        out[state[3]] = (state[1] >> shift) & 255
        state[3] += 1
