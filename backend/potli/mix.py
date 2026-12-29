"""Context mixing: many small models guess the next bit and a mixer weighs their guesses.

This is the slowest and strongest method here. It belongs to the family of PAQ and lpaq by
Matt Mahoney. Each model looks at a different context (the last byte, the last two, the current
word and so on) and remembers what came next. The mixer is a tiny neural network with one layer.
It learns while it runs, bit by bit, which models to trust.

The decoder makes the same guesses, because it knows the same past. So nothing about the model
is stored in the file.
"""
import numpy as np

from . import coder
from .bits import CorruptData, as_array, bit_length
from .coder import SQUASH, STRETCH
from .jit import fast

MODELS = 8  # orders 1, 2, 3, 4 and 6, the word, the word pair, and the row above
INPUTS = 2 * MODELS + 3
RECIPROCAL = np.array([65536 // (n + 2) if n else 32768 for n in range(256)], dtype=np.int64)
# How often a guess was tried, in 12 classes: 0, 1, 2 ... 6, then doubling.
EXPERIENCE = np.array([min(n, 6) if n < 8 else min(4 + n.bit_length(), 11) for n in range(1024)],
                      dtype=np.int64)


@fast
def _find(slots, first, bucket_bits, h):
    """Finds the 16 slots for a context. Slot 0 holds a check number and 1..15 hold a tree
    of guesses for the next 4 bits. The less used of two places is given up when full."""
    check = h & 0xFFFF | 1
    a = first + (((h >> 16) & ((1 << bucket_bits) - 1)) << 4)
    if slots[a] == check:
        return a
    b = a ^ 16
    if slots[b] == check:
        return b
    if slots[a] and slots[b] and (slots[b + 1] & 1023) < (slots[a + 1] & 1023):
        a = b
    elif slots[a] and not slots[b]:
        a = b
    slots[a] = check
    for k in range(1, 16):
        slots[a + k] = 1 << 31  # chance one half, seen 0 times
    return a


@fast
def _hash(a, b):
    h = (a * 0x2F0B4C47 + b * 0x1E35A7BD + 0x3C6EF372) & 0xFFFFFFFFFFFF
    return (h ^ (h >> 23)) & 0xFFFFFFFFFFFF


@fast
def _dot(x, w):
    # 32-bit sums let the processor multiply eight pairs at once.
    total = np.int32(0)
    for k in range(INPUTS):
        total = np.int32(total + np.int32(x[k] * np.int32(w[k] >> 3)))
    return int(total) >> 13


@fast
def _train(x, w, error):
    error = np.int32(error)
    for k in range(INPUTS):
        w[k] += np.int32(np.int32(x[k] * error) + 0x4000) >> 15


@fast
def _run(data, buf, n, decoding, stride, costs, stretch, squash, reciprocal,
         experience, bucket_bits):
    """Codes n bytes. `costs`, if not empty, receives the price of every byte in bits."""
    state = coder.new_state(buf, decoding)
    room = 16 << bucket_bits  # each model has its own part of one long table
    table = np.zeros(MODELS * room, dtype=np.uint32)
    base = np.zeros(MODELS, dtype=np.int64)
    hashes = np.zeros(MODELS, dtype=np.int64)
    order0 = np.full(256, 1 << 31, dtype=np.uint32)
    # refine[model, experience, guess] -> what really happened in that situation
    refine = np.zeros(MODELS * 12 * 33, dtype=np.int32)
    for k in range(len(refine)):
        refine[k] = squash[min(4095, k % 33 * 128)]
    nearest = np.zeros(MODELS, dtype=np.int64)
    x = np.zeros(INPUTS, dtype=np.int32)
    weights_a = np.full((256 * 3, INPUTS), 9000, dtype=np.int32)
    weights_b = np.full((2048, INPUTS), 9000, dtype=np.int32)
    final_1 = np.zeros((256, 33), dtype=np.int32)
    final_2 = np.zeros((1 << 16, 33), dtype=np.int32)
    for g in range(33):
        final_1[:, g] = final_2[:, g] = squash[min(4095, g * 128)]
    match_bits = max(10, min(18, bit_length(n)))
    match_head = np.zeros(1 << match_bits, dtype=np.int32)
    match_guess = np.full((64, 2), 1 << 15, dtype=np.int32)
    match_at = match_len = 0
    word = last_word = 0
    history = 0  # the last 8 bytes

    for i in range(n):
        byte = 0 if decoding else int(data[i])
        node = 1  # the bits of this byte so far, with a 1 in front
        price = 0.0
        predicted = int(data[match_at]) | 256 if match_len else 0
        above = int(data[i - stride]) if stride and i >= stride else 0
        column = i % stride if stride else 0
        c1 = history & 255
        hashes[0] = _hash(c1, 1)
        hashes[1] = _hash(history & 0xFFFF, 2)
        hashes[2] = _hash(history & 0xFFFFFF, 3)
        hashes[3] = _hash(history & 0xFFFFFFFF, 4)
        hashes[4] = _hash(history & 0xFFFFFFFFFFFF, 5)
        hashes[5] = _hash(word, 6 + c1 * 16)
        hashes[6] = _hash(word ^ last_word * 0x9E3779B1 & 0xFFFFFFFFFF, 7)
        if stride:
            hashes[7] = _hash(above << 8 | c1, 8 + column * 16)
        else:
            hashes[7] = _hash(history & 0xFFFF00, 9)  # skip a byte: helps with binary data
        for m in range(MODELS):
            base[m] = _find(table, m * room, bucket_bits, hashes[m])

        for bit_no in range(8):
            if bit_no == 4:
                for m in range(MODELS):
                    base[m] = _find(table, m * room, bucket_bits, _hash(hashes[m], node + 256))
            slot = node if bit_no < 4 else (node & ((1 << (bit_no - 4)) - 1)) | 1 << (bit_no - 4)

            # 1. Every model guesses.
            for m in range(MODELS):
                entry = int(table[base[m] + slot])
                seen = entry & 1023
                guess = stretch[entry >> 20]
                if seen == 0:
                    x[2 * m] = x[2 * m + 1] = 0
                else:
                    x[2 * m] = guess
                    at = (guess + 2048) >> 7
                    part = (guess + 2048) & 127
                    r = (m * 12 + experience[seen]) * 33 + at
                    nearest[m] = r + (part >> 6)
                    x[2 * m + 1] = stretch[(refine[r] * (128 - part) + refine[r + 1] * part) >> 11]
            x[2 * MODELS] = stretch[int(order0[node]) >> 20]
            expected = 0
            length_class = 0
            x[2 * MODELS + 1] = 0
            if predicted and (predicted >> (8 - bit_no)) == node:
                expected = (predicted >> (7 - bit_no)) & 1
                length_class = min(match_len, 15) if match_len < 16 \
                    else min(12 + bit_length(match_len) - 1, 31)
                guess = stretch[match_guess[length_class, 0] >> 4]
                x[2 * MODELS + 1] = guess if expected else -guess
            x[2 * MODELS + 2] = 256

            # 2. The mixer adds them up, weighted by how well each has done.
            group = 0 if c1 < 32 else 1 if c1 < 128 else 2
            wa = weights_a[group * 256 + node]
            wb = weights_b[min(length_class, 31) * 8 + bit_no + (256 * (above >> 5) if stride else 0)]
            dot_a = max(-2047, min(2047, _dot(x, wa)))
            dot_b = max(-2047, min(2047, _dot(x, wb)))
            p_a, p_b = squash[dot_a + 2048], squash[dot_b + 2048]
            dot = (dot_a + dot_b) >> 1
            p = squash[dot + 2048]

            # 3. A last correction from what happened after similar guesses.
            at = (dot + 2048) >> 7
            part = (dot + 2048) & 127
            f1 = final_1[node]
            f2 = final_2[(_hash(history & 0xFFFF, node) >> 8) & 0xFFFF]
            q1 = (f1[at] * (128 - part) + f1[at + 1] * part) >> 7
            q2 = (f2[at] * (128 - part) + f2[at + 1] * part) >> 7
            p = max(24, min(65536 - 24, (2 * p + q1 + q2) >> 2))

            if decoding:
                bit = coder.decode(state, buf, p)
            else:
                bit = (byte >> (7 - bit_no)) & 1
                coder.encode(state, buf, bit, p)
            if len(costs):
                price -= np.log2((p if bit else 65536 - p) / 65536)

            # 4. Everyone learns from the answer.
            target = 65535 if bit else 0
            error_a = ((bit << 16) - p_a) * 5 >> 5
            error_b = ((bit << 16) - p_b) * 5 >> 5
            _train(x, wa, error_a)
            _train(x, wb, error_b)
            near = at + (part >> 6)
            f1[near] += (target - f1[near]) >> 6
            f2[near] += (target - f2[near]) >> 6
            for m in range(MODELS):
                entry = int(table[base[m] + slot])
                seen = entry & 1023
                p22 = entry >> 10
                if seen:
                    r = nearest[m]
                    refine[r] += (target - refine[r]) >> 6
                p22 += (((bit << 22) - bit - p22) >> 3) * reciprocal[seen] >> 13
                if seen < 250:
                    seen += 1
                table[base[m] + slot] = p22 << 10 | seen
            entry = int(order0[node])
            p22 = entry >> 10
            order0[node] = (p22 + (((bit << 22) - bit - p22) >> 6)) << 10
            if length_class:
                hit = 65535 if bit == expected else 0
                match_guess[length_class, 0] += (hit - match_guess[length_class, 0]) >> 6
            node = node << 1 | bit

        byte = node & 255
        data[i] = byte
        if len(costs):
            costs[i] = price
        history = (history << 8 | byte) & 0xFFFFFFFFFFFFFF
        letter = byte | 32 if 65 <= byte <= 90 else byte
        if 97 <= letter <= 122 or byte >= 128 or 48 <= byte <= 57:
            word = _hash(word, letter)
        elif word:
            last_word, word = word, 0

        # Follow the last match, or look up where the last 6 bytes appeared before.
        if match_len and int(data[match_at]) == byte:
            match_len += 1
            match_at += 1
        else:
            match_len = 0
        h = (_hash(history & 0xFFFFFFFFFFFF, 77) >> 12) & ((1 << match_bits) - 1)
        if match_len == 0:
            match_at = int(match_head[h])
            if match_at > 0:
                while match_len < 400 and match_at - match_len > 0 \
                        and data[match_at - match_len - 1] == data[i - match_len]:
                    match_len += 1
        match_head[h] = i + 1
        if not decoding and state[3] + 64 > len(buf):
            return -1
    if not decoding:
        coder.finish(state, buf)
    return state[3]


def _table_bits(n: int) -> int:
    return max(8, min(18, n.bit_length() - 2))


def _encode(data: np.ndarray, stride: int, costs: np.ndarray) -> bytes:
    n = len(data)
    buf = np.empty(n + n // 8 + 1024, dtype=np.uint8)
    size = _run(data.copy(), buf, n, False, stride, costs, STRETCH, SQUASH, RECIPROCAL,
                EXPERIENCE, _table_bits(n))
    if size < 0:
        return b"\0" + data.tobytes()
    return b"\1" + stride.to_bytes(2, "little") + buf[:size].tobytes()


def compress(data, stride: int = 0) -> bytes:
    """`stride` is the row length of binary tables and pictures, or 0."""
    return _encode(as_array(data), stride, np.zeros(0))


def byte_costs(data) -> np.ndarray:
    """How many bits the strongest method spends on every byte."""
    data = as_array(data)
    costs = np.zeros(len(data))
    _encode(data, 0, costs)
    return costs


def decompress(data, size: int) -> bytes:
    data = as_array(data)
    if len(data) and data[0] == 0 and len(data) == size + 1:
        return data[1:].tobytes()
    if len(data) < 7 or data[0] != 1:
        raise CorruptData("damaged block")
    out = np.zeros(size, dtype=np.uint8)
    stride = int.from_bytes(data[1:3].tobytes(), "little")
    used = _run(out, data[3:].copy(), size, True, stride, np.zeros(0), STRETCH, SQUASH, RECIPROCAL,
                EXPERIENCE, _table_bits(size))
    if used > len(data):
        raise CorruptData("damaged block")
    return out.tobytes()
