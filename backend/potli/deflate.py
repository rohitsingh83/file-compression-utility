"""DEFLATE (RFC 1951) and the gzip wrapper (RFC 1952), in both directions.

The output is a real .gz file: gunzip, 7-Zip and browsers open it. That also makes the
other programs a referee for this code.
"""
import numpy as np

from .bits import CorruptData, as_array, crc32
from .huffman import canonical, code_lengths, decode_table, reverse_bits
from .jit import fast
from .lz77 import parse

WINDOW = 32768
MAX_MATCH = 258
BLOCK_SYMBOLS = 32768  # a new block may use new Huffman codes, so follow changes in the data

# Match lengths 3..258 are sent as codes 257..285, distances 1..32768 as codes 0..29.
LEN_BASE = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
                     67, 83, 99, 115, 131, 163, 195, 227, 258], dtype=np.int64)
LEN_EXTRA = np.array([0] * 8 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4 + [0], dtype=np.int64)
DIST_BASE = np.array([1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
                      769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577],
                     dtype=np.int64)
DIST_EXTRA = np.array([0, 0, 0, 0] + [i // 2 - 1 for i in range(4, 30)], dtype=np.int64)
LEN_CODE = np.array([0] * 3 + [int(np.searchsorted(LEN_BASE, n, side="right")) - 1
                               for n in range(3, 259)], dtype=np.int64)
CL_ORDER = np.array([16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15],
                    dtype=np.int64)
FIXED_LIT = np.array([8] * 144 + [9] * 112 + [7] * 24 + [8] * 8, dtype=np.int64)
FIXED_DIST = np.full(30, 5, dtype=np.int64)


@fast
def _put(out, state, value, width):
    """state = [bit buffer, bits in it, next byte]. Bits go in from the low end."""
    state[0] |= value << state[1]
    state[1] += width
    while state[1] >= 8:
        out[state[2]] = state[0] & 255
        state[2] += 1
        state[0] >>= 8
        state[1] -= 8


@fast
def _dist_code(distance, dist_base):
    lo, hi = 0, 29
    while lo < hi:  # binary search for the last base that is not above the distance
        mid = (lo + hi + 1) >> 1
        if dist_base[mid] <= distance:
            lo = mid
        else:
            hi = mid - 1
    return lo


@fast
def _run_lengths(lengths):
    """The code lengths themselves are mostly runs. 16 = repeat last, 17 and 18 = zeros."""
    out = np.zeros((len(lengths), 3), dtype=np.int64)  # symbol, extra value, extra bits
    count = i = 0
    n = len(lengths)
    while i < n:
        run = 1
        while i + run < n and lengths[i + run] == lengths[i]:
            run += 1
        if lengths[i] == 0 and run >= 3:
            run = min(run, 138)
            if run <= 10:
                out[count, 0], out[count, 1], out[count, 2] = 17, run - 3, 3
            else:
                out[count, 0], out[count, 1], out[count, 2] = 18, run - 11, 7
            i += run
        elif run >= 4:
            run = min(run - 1, 6)
            out[count, 0] = lengths[i]
            count += 1
            out[count, 0], out[count, 1], out[count, 2] = 16, run - 3, 2
            i += run + 1
        else:
            out[count, 0] = lengths[i]
            i += 1
        count += 1
    return out[:count]


@fast
def _put_symbols(out, state, litlen, dist, lit_len, dist_len, len_base, len_extra, dist_base,
                 dist_extra, len_code):
    lit_codes = canonical(lit_len, 15)
    dist_codes = canonical(dist_len, 15)
    for s in range(len(lit_len)):
        lit_codes[s] = reverse_bits(lit_codes[s], lit_len[s])
    for s in range(len(dist_len)):
        dist_codes[s] = reverse_bits(dist_codes[s], dist_len[s])
    for k in range(len(litlen)):
        if dist[k] == 0:
            _put(out, state, lit_codes[litlen[k]], lit_len[litlen[k]])
            continue
        c = len_code[litlen[k]]
        _put(out, state, lit_codes[257 + c], lit_len[257 + c])
        _put(out, state, litlen[k] - len_base[c], len_extra[c])
        d = _dist_code(dist[k], dist_base)
        _put(out, state, dist_codes[d], dist_len[d])
        _put(out, state, dist[k] - dist_base[d], dist_extra[d])
    _put(out, state, lit_codes[256], lit_len[256])


@fast
def _encode(data, lits, mlen, off, block_symbols, len_base, len_extra, dist_base, dist_extra,
            len_code, cl_order, fixed_lit, fixed_dist):
    n = len(data)
    out = np.zeros(n + n // 1000 + 1024 + 5 * (n // 60000 + 1), dtype=np.uint8)
    state = np.zeros(3, dtype=np.int64)
    # One entry per symbol: a literal byte with distance 0, or a match length and distance.
    total = lits.sum() + (mlen > 0).sum()
    litlen = np.zeros(total, dtype=np.int32)
    dist = np.zeros(total, dtype=np.int32)
    t = i = 0
    for k in range(len(lits)):
        for _ in range(lits[k]):
            litlen[t] = data[i]
            t += 1
            i += 1
        if mlen[k]:
            litlen[t], dist[t] = mlen[k], off[k]
            t += 1
            i += mlen[k]

    done = raw_at = 0
    while True:
        end = min(total, done + block_symbols)
        ll, dd = litlen[done:end], dist[done:end]
        lit_count = np.zeros(286, dtype=np.int64)
        dist_count = np.zeros(30, dtype=np.int64)
        lit_count[256] = 1
        extra_bits = raw = 0
        for k in range(len(ll)):
            if dd[k]:
                c, d = len_code[ll[k]], _dist_code(dd[k], dist_base)
                lit_count[257 + c] += 1
                dist_count[d] += 1
                extra_bits += len_extra[c] + dist_extra[d]
                raw += ll[k]
            else:
                lit_count[ll[k]] += 1
                raw += 1
        lit_len = code_lengths(lit_count, 15)
        dist_len = code_lengths(dist_count, 15)
        if dist_len.max() == 0:
            dist_len[0] = 1  # some decoders insist on one distance code
        n_lit, n_dist = 286, 30
        while n_lit > 257 and lit_len[n_lit - 1] == 0:
            n_lit -= 1
        while n_dist > 1 and dist_len[n_dist - 1] == 0:
            n_dist -= 1
        runs = _run_lengths(np.concatenate((lit_len[:n_lit], dist_len[:n_dist])))
        cl_count = np.zeros(19, dtype=np.int64)
        for k in range(len(runs)):
            cl_count[runs[k, 0]] += 1
        cl_len = code_lengths(cl_count, 7)
        n_cl = 19
        while n_cl > 4 and cl_len[cl_order[n_cl - 1]] == 0:
            n_cl -= 1

        fixed_bits = extra_bits
        own_bits = extra_bits + 14 + 3 * n_cl + runs[:, 2].sum() + (cl_count * cl_len).sum()
        for s in range(286):
            fixed_bits += lit_count[s] * fixed_lit[s]
            own_bits += lit_count[s] * lit_len[s]
        for s in range(30):
            fixed_bits += dist_count[s] * 5
            own_bits += dist_count[s] * dist_len[s]
        last = 1 if end == total else 0

        if 8 * (raw + 5 * (raw // 65535 + 1)) <= min(fixed_bits, own_bits):  # store as it is
            at = raw_at
            while True:
                size = min(65535, raw_at + raw - at)
                final = last if at + size == raw_at + raw else 0
                _put(out, state, final, 3)
                _put(out, state, 0, (8 - state[1]) & 7)
                _put(out, state, size, 16)
                _put(out, state, size ^ 65535, 16)
                out[state[2]:state[2] + size] = data[at:at + size]
                state[2] += size
                at += size
                if at == raw_at + raw:
                    break
        elif fixed_bits <= own_bits:
            _put(out, state, last | 1 << 1, 3)
            _put_symbols(out, state, ll, dd, fixed_lit, fixed_dist, len_base, len_extra,
                         dist_base, dist_extra, len_code)
        else:
            _put(out, state, last | 2 << 1, 3)
            _put(out, state, n_lit - 257, 5)
            _put(out, state, n_dist - 1, 5)
            _put(out, state, n_cl - 4, 4)
            for k in range(n_cl):
                _put(out, state, cl_len[cl_order[k]], 3)
            cl_codes = canonical(cl_len, 7)
            for k in range(len(runs)):
                s = runs[k, 0]
                _put(out, state, reverse_bits(cl_codes[s], cl_len[s]), cl_len[s])
                _put(out, state, runs[k, 1], runs[k, 2])
            _put_symbols(out, state, ll, dd, lit_len, dist_len, len_base, len_extra,
                         dist_base, dist_extra, len_code)
        raw_at += raw
        done = end
        if last:
            break
    _put(out, state, 0, (8 - state[1]) & 7)
    return out[:state[2]].copy()


@fast
def _need(src, state, width):
    """state = [bit buffer, bits in it, next byte, padding bytes read past the end]."""
    while state[1] < width:
        if state[2] < len(src):
            state[0] |= int(src[state[2]]) << state[1]
        else:
            state[3] += 1
        state[2] += 1
        state[1] += 8


@fast
def _take(src, state, width):
    _need(src, state, width)
    value = state[0] & ((1 << width) - 1)
    state[0] >>= width
    state[1] -= width
    return value


@fast
def _symbol(src, state, table, limit):
    _need(src, state, limit)
    entry = table[state[0] & ((1 << limit) - 1)]
    width = entry & 15
    if width == 0:
        return -1
    state[0] >>= width
    state[1] -= width
    return entry >> 4


@fast
def _decode(src, room, len_base, len_extra, dist_base, dist_extra, cl_order, fixed_lit, fixed_dist):
    """Returns (bytes, length, bytes read). Length -1 = damaged, -2 = needs more room."""
    out = np.empty(room, dtype=np.uint8)
    state = np.zeros(4, dtype=np.int64)
    o = 0
    while True:
        last = _take(src, state, 1)
        kind = _take(src, state, 2)
        if state[3] > 8 or kind == 3:
            return out, -1, 0
        if kind == 0:
            _take(src, state, state[1] & 7)
            size = _take(src, state, 16)
            if size != _take(src, state, 16) ^ 65535 or state[3]:
                return out, -1, 0
            at = state[2] - state[1] // 8
            if at + size > len(src):
                return out, -1, 0
            if o + size > room:
                return out, -2, 0
            out[o:o + size] = src[at:at + size]
            o += size
            state[0] = state[1] = 0
            state[2] = at + size
        else:
            if kind == 1:
                lit_len, dist_len = fixed_lit, fixed_dist
            else:
                n_lit = _take(src, state, 5) + 257
                n_dist = _take(src, state, 5) + 1
                n_cl = _take(src, state, 4) + 4
                if n_lit > 286 or n_dist > 30:
                    return out, -1, 0
                cl_len = np.zeros(19, dtype=np.int64)
                for k in range(n_cl):
                    cl_len[cl_order[k]] = _take(src, state, 3)
                table = decode_table(cl_len, 7)
                if len(table) == 0:
                    return out, -1, 0
                lengths = np.zeros(n_lit + n_dist, dtype=np.int64)
                k = 0
                while k < len(lengths):
                    s = _symbol(src, state, table, 7)
                    if s < 0 or state[3] > 8:
                        return out, -1, 0
                    if s < 16:
                        lengths[k] = s
                        k += 1
                        continue
                    value = 0
                    if s == 16:
                        if k == 0:
                            return out, -1, 0
                        value = lengths[k - 1]
                        run = 3 + _take(src, state, 2)
                    elif s == 17:
                        run = 3 + _take(src, state, 3)
                    else:
                        run = 11 + _take(src, state, 7)
                    if k + run > len(lengths):
                        return out, -1, 0
                    lengths[k:k + run] = value
                    k += run
                lit_len, dist_len = lengths[:n_lit].copy(), lengths[n_lit:].copy()
            lit_table = decode_table(lit_len, 15)
            dist_table = decode_table(dist_len, 15)
            if len(lit_table) == 0 or len(dist_table) == 0:
                return out, -1, 0
            while True:
                s = _symbol(src, state, lit_table, 15)
                if s < 0 or s > 285 or state[3] > 8:
                    return out, -1, 0
                if s < 256:
                    if o == room:
                        return out, -2, 0
                    out[o] = s
                    o += 1
                    continue
                if s == 256:
                    break
                length = len_base[s - 257] + _take(src, state, len_extra[s - 257])
                d = _symbol(src, state, dist_table, 15)
                if d < 0 or d > 29:
                    return out, -1, 0
                distance = dist_base[d] + _take(src, state, dist_extra[d])
                if distance > o:
                    return out, -1, 0
                if o + length > room:
                    return out, -2, 0
                for k in range(o, o + length):
                    out[k] = out[k - distance]
                o += length
        if last:
            break
    used = state[2] - state[1] // 8
    if used > len(src):
        return out, -1, 0
    return out, o, used


def compress(data, effort: int = 6) -> bytes:
    data = as_array(data)
    depth, nice, lazy = {1: (4, 16, False), 6: (64, 128, True), 9: (1024, 258, True)}[effort]
    lits, mlen, off = parse(data, 0, WINDOW, depth, nice, MAX_MATCH, lazy, 3)
    return _encode(data, lits, mlen, off, BLOCK_SYMBOLS, LEN_BASE, LEN_EXTRA, DIST_BASE,
                   DIST_EXTRA, LEN_CODE, CL_ORDER, FIXED_LIT, FIXED_DIST).tobytes()


def _inflate(src: np.ndarray, room: int, limit: int):
    room = min(max(room, 1), limit)
    while True:
        out, size, used = _decode(src, room, LEN_BASE, LEN_EXTRA, DIST_BASE, DIST_EXTRA, CL_ORDER,
                                  FIXED_LIT, FIXED_DIST)
        if size == -2 and room < limit:
            room = min(room * 4, limit)
            continue
        if size == -2:
            raise CorruptData("the data unpacks to more than the allowed size")
        if size < 0:
            raise CorruptData("damaged DEFLATE stream")
        return out[:size], int(used)


def decompress(data, size: int) -> bytes:
    out, _ = _inflate(as_array(data), size, max(size, 1))
    if len(out) != size:
        raise CorruptData("damaged DEFLATE stream")
    return out.tobytes()


def gzip_compress(data, effort: int = 9) -> bytes:
    body = compress(data, effort)
    header = b"\x1f\x8b\x08\0\0\0\0\0\x02\xff"
    return header + body + crc32(data).to_bytes(4, "little") + (len(data) & 0xFFFFFFFF).to_bytes(4, "little")


def gzip_decompress(blob: bytes, limit: int = 1 << 30) -> bytes:
    """Reads any .gz file, including several joined end to end. `limit` stops zip bombs."""
    out = bytearray()
    pos = 0
    while pos < len(blob):
        if blob[pos:pos + 3] != b"\x1f\x8b\x08" or len(blob) < pos + 18:
            raise CorruptData("not a gzip file")
        flags = blob[pos + 3]
        pos += 10
        if flags & 4:
            pos += 2 + int.from_bytes(blob[pos:pos + 2], "little")
        for bit in (8, 16):  # file name, comment: text that ends with a zero byte
            if flags & bit:
                end = blob.find(b"\0", pos)
                if end < 0:
                    raise CorruptData("not a gzip file")
                pos = end + 1
        if flags & 2:
            pos += 2
        src = as_array(blob)[pos:]
        part, used = _inflate(src, 4 * len(src), max(1, limit - len(out)))
        pos += used
        if crc32(part) != int.from_bytes(blob[pos:pos + 4], "little"):
            raise CorruptData("gzip checksum does not match")
        if len(part) & 0xFFFFFFFF != int.from_bytes(blob[pos + 4:pos + 8], "little"):
            raise CorruptData("gzip length does not match")
        out += part.tobytes()
        pos += 8
    return bytes(out)
