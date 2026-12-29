"""Shows the algorithms at work. It calls the same functions that pack the files."""
import numpy as np

from . import bwt, huffman, lz77, mix
from .bits import as_array
from .detect import entropy, histogram
from .suffix import suffix_array


def xray(text: str) -> dict:
    """The price of every byte with context mixing, and the copies LZ77 would make."""
    data = text.encode()
    costs = mix.byte_costs(data)
    lits, lengths, offsets = lz77.parse(as_array(data), 0, 1 << 20, 256, 1 << 20, 1 << 30, True, 4)
    copies = []
    at = 0
    for lit, length, offset in zip(lits.tolist(), lengths.tolist(), offsets.tolist()):
        at += lit
        if length:
            copies.append([at, length, offset])
        at += length
    return {"costs": [round(float(c), 2) for c in costs], "copies": copies, "bytes": len(data),
            "bits": round(float(costs.sum()), 1), "entropy": round(entropy(data), 3)}


def _huffman(data: np.ndarray) -> dict:
    counts = histogram(data)
    letters = np.flatnonzero(counts)
    parent, root = huffman.tree(counts)
    lengths = huffman.code_lengths(counts, 15)
    codes = huffman.canonical(lengths, 15)
    weight = {int(s): int(counts[s]) for s in letters}
    joins = []
    children: dict[int, list[int]] = {}
    for v in range(root):
        if parent[v] >= 0:
            children.setdefault(int(parent[v]), []).append(v)
    for node in range(256, root + 1):  # nodes are numbered in the order they were made
        a, b = sorted(children[node], key=lambda v: (weight[v], v))
        weight[node] = weight[a] + weight[b]
        joins.append([a, b, node])
    return {"leaves": [{"id": int(s), "count": int(counts[s]), "code": format(int(codes[s]), f"0{lengths[s]}b")}
                       for s in letters], "joins": joins, "weight": weight, "root": int(root),
            "bits": int((counts * lengths).sum())}


def _lz(data: np.ndarray) -> list[dict]:
    lits, lengths, offsets = lz77.parse(data, 0, 1 << 20, 256, 1 << 20, 1 << 30, True, 3)
    out = []
    at = 0
    for lit, length, offset in zip(lits.tolist(), lengths.tolist(), offsets.tolist()):
        out += [{"at": at + k, "length": 1, "offset": 0} for k in range(lit)]
        at += lit
        if length:
            out.append({"at": at, "length": length, "offset": offset})
        at += length
    return out


def steps(text: str) -> dict:
    data = as_array(text.encode())
    last, row = bwt.transform(data)
    order = suffix_array(data)
    return {"bytes": data.tolist(), "huffman": _huffman(data), "lz": _lz(data),
            "bwt": {"order": order.tolist(), "last": last.tolist(), "row": row,
                    "ranks": bwt.move_to_front(last).tolist()}}
