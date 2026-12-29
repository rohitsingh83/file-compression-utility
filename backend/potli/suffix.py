"""SA-IS: sorts all suffixes of a text in linear time (Nong, Zhang and Chan, 2009).

A suffix is type S if it is smaller than the suffix one place to its right, else type L.
An LMS position is an S with an L just before it. Once the LMS suffixes are in order, two
sweeps over the array put every other suffix in place ("induced sorting"). To order the LMS
suffixes, name each LMS piece by its rank. If two pieces share a name, the names form a
shorter text, at most half as long, and the same method sorts that.
"""
import numpy as np

from .jit import fast


@fast
def _types(text):
    n = len(text)
    small = np.zeros(n, dtype=np.bool_)
    small[n - 1] = True
    for i in range(n - 2, -1, -1):
        small[i] = text[i] < text[i + 1] or (text[i] == text[i + 1] and small[i + 1])
    return small


@fast
def _edges(text, letters, ends):
    """Where the bucket of each letter starts, or one past where it ends."""
    size = np.zeros(letters, dtype=np.int64)
    for c in text:
        size[c] += 1
    total = 0
    for c in range(letters):
        total += size[c]
        size[c] = total if ends else total - size[c]
    return size


@fast
def _induce(text, letters, small, order):
    n = len(text)
    sa = np.full(n, -1, dtype=np.int32)
    tail = _edges(text, letters, True)
    for k in range(len(order) - 1, -1, -1):  # LMS positions go to the ends of their buckets
        c = text[order[k]]
        tail[c] -= 1
        sa[tail[c]] = order[k]
    front = _edges(text, letters, False)
    for k in range(n):  # left to right places type L
        j = sa[k] - 1
        if j >= 0 and not small[j]:
            sa[front[text[j]]] = j
            front[text[j]] += 1
    tail = _edges(text, letters, True)
    for k in range(n - 1, -1, -1):  # right to left places type S
        j = sa[k] - 1
        if j >= 0 and small[j]:
            tail[text[j]] -= 1
            sa[tail[text[j]]] = j
    return sa


@fast
def _is_lms(small, i):
    return i > 0 and small[i] and not small[i - 1]


@fast
def _lms_positions(small):
    found = np.empty(len(small) // 2 + 1, dtype=np.int32)
    count = 0
    for i in range(1, len(small)):
        if _is_lms(small, i):
            found[count] = i
            count += 1
    return found[:count].copy()


@fast
def _name_pieces(text, small, sa, lms):
    """Gives equal LMS pieces equal names, in sorted order. Returns (names, how many)."""
    n = len(text)
    name_at = np.full(n, -1, dtype=np.int32)
    names = -1
    before = -1
    for i in sa:
        if not _is_lms(small, i):
            continue
        same = before >= 0
        if same:
            k = 0
            while True:
                if i + k >= n or before + k >= n or text[i + k] != text[before + k] \
                        or small[i + k] != small[before + k]:
                    same = False
                    break
                if k > 0 and (_is_lms(small, i + k) or _is_lms(small, before + k)):
                    same = _is_lms(small, i + k) and _is_lms(small, before + k)
                    break
                k += 1
        if not same:
            names += 1
        name_at[i] = names
        before = i
    return name_at[lms], names + 1


def _sort(text: np.ndarray, letters: int) -> np.ndarray:
    """`text` must end with a 0 that appears nowhere else."""
    small = _types(text)
    lms = _lms_positions(small)
    sa = _induce(text, letters, small, lms)
    if len(lms) < 2:
        return sa
    names, count = _name_pieces(text, small, sa, lms)
    if count == len(names):
        order = np.empty(count, dtype=np.int32)
        order[names] = np.arange(count, dtype=np.int32)
    else:
        order = _sort(names, count)
    return _induce(text, letters, small, lms[order])


def suffix_array(data: np.ndarray) -> np.ndarray:
    """Start positions of all suffixes in order. The empty suffix comes first."""
    if len(data) == 0:
        return np.zeros(1, dtype=np.int32)
    text = np.zeros(len(data) + 1, dtype=np.int32)
    text[:-1] = data
    text[:-1] += 1
    return _sort(text, 257)
