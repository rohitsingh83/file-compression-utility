"""The building blocks, each checked against a slower and simpler method."""
import heapq
import itertools
import random

import numpy as np
import pytest
from conftest import SHAPES, sound, table

from potli import budget, bwt, chunker, detect, dictionary, engine, huffman, parity, transform
from potli import expand, squeeze
from potli.bits import CorruptData, as_array
from potli.heap import pop, push
from potli.lz77 import parse, parse_optimal
from potli.suffix import suffix_array


def test_heap_against_heapq():
    r = random.Random(1)
    keys, vals = np.zeros(500, np.int64), np.zeros(500, np.int64)
    size, other = 0, []
    for _ in range(4000):
        if other and (r.random() < .5 or len(other) > 480):
            key, val, size = pop(keys, vals, size)
            assert (key, val) == heapq.heappop(other)
        else:
            item = (r.randrange(50), r.randrange(1000))
            size = push(keys, vals, size, *item)
            heapq.heappush(other, item)
        assert size == len(other)


def _best_cost(counts, limit):
    """Tries every set of code lengths that satisfies Kraft's inequality."""
    best = None
    for lengths in itertools.product(range(1, limit + 1), repeat=len(counts)):
        if sum(2.0 ** -n for n in lengths) <= 1:
            cost = sum(c * n for c, n in zip(counts, lengths))
            best = cost if best is None else min(best, cost)
    return best


@pytest.mark.parametrize("limit", [3, 4])
def test_code_lengths_are_optimal(limit):
    r = random.Random(limit)
    for _ in range(25):
        counts = [int(r.expovariate(.02)) + 1 for _ in range(r.randrange(2, 7))]
        lengths = huffman.code_lengths(np.array(counts), limit)
        assert lengths.max() <= limit and sum(2.0 ** -n for n in lengths) <= 1
        assert (lengths * counts).sum() == _best_cost(counts, limit)


def test_canonical_codes_are_prefix_free():
    counts = np.array([int(1.6 ** k) for k in range(30)])  # deep tree: forces the length limit
    lengths = huffman.code_lengths(counts, 12)
    codes = [format(c, f"0{n}b") for c, n in zip(huffman.canonical(lengths, 12), lengths)]
    assert lengths.max() == 12
    assert not any(a != b and b.startswith(a) for a in codes for b in codes)


def test_suffix_array_against_sorting(data):
    data = data[:3000]
    simple = sorted(range(len(data) + 1), key=lambda i: data[i:])
    assert suffix_array(as_array(data)).tolist() == simple


def test_suffix_array_on_many_small_texts():
    r = random.Random(2)
    for _ in range(400):
        data = bytes(r.choices(b"ab" if r.random() < .5 else b"abcd", k=r.randrange(0, 40)))
        assert suffix_array(as_array(data)).tolist() == sorted(range(len(data) + 1), key=lambda i: data[i:])


def test_bwt_of_banana():
    last, row = bwt.transform(b"banana")
    assert last.tobytes() == b"annbaa" and row == 4
    assert bwt.inverse(last, row).tobytes() == b"banana"


def test_move_to_front():
    assert bwt.move_to_front(as_array(b"\0\0\1\1\0")).tolist() == [0, 0, 1, 0, 1]


@pytest.mark.parametrize("optimal", [False, True])
def test_sequences_rebuild_the_text(data, optimal):
    a = as_array(data)
    if optimal:
        lits, mlen, off = parse_optimal(a, 0, 1 << 20, 32, 128, 1)
    else:
        lits, mlen, off = parse(a, 0, 1 << 20, 32, 128, 1 << 30, True, 4)
    out = bytearray()
    for n, length, offset in zip(lits, mlen, off):
        out += data[len(out):len(out) + n]
        assert length == 0 or 0 < offset <= len(out)
        for _ in range(length):
            out.append(out[-offset])
    assert bytes(out) == data


@pytest.mark.parametrize("stride,width", [(1, 1), (3, 1), (2, 2), (4, 2), (700, 1)])
def test_delta(data, stride, width):
    assert transform.undo_delta(transform.delta(data, stride, width)) == data


def test_columns():
    whole = table()
    for data in (whole, whole[7:-9], whole.rstrip(b"\n"), b"\n" + whole + b"\n"):
        coded = transform.columns(data, ord(","))
        if coded is not None:
            assert transform.undo_columns(coded) == data
    assert transform.columns(whole, ord(",")) is not None
    assert transform.columns(b"a,b\nc,d\ne\nf,g\nh,i\nj,k\n", ord(",")) is None


def test_columns_keep_odd_numbers():
    rows = [b"x,y"] + [b"%s,1" % n for n in (b"007", b"+5", b"-0", b"", b" 3", b"12345678901234567890", b"-8")]
    data = b"\n".join(rows * 3) + b"\n"
    assert transform.undo_columns(transform.columns(data, ord(","))) == data


def test_damaged_columns():
    coded = transform.columns(table(), ord(","))
    r = random.Random(3)
    for _ in range(300):
        bad = bytearray(coded)
        bad[r.randrange(min(60, len(bad)))] = r.randrange(256)
        try:
            transform.undo_columns(bytes(bad[:r.randrange(1, len(bad) + 1)]))
        except CorruptData:
            pass


def test_detector():
    facts = detect.examine(table(), "orders.csv")
    assert facts.kind == "table" and facts.separator == ord(",")
    assert detect.examine(sound()).delta is not None
    assert detect.examine(random.Random(1).randbytes(70_000)).packed
    assert detect.examine(b"\xff\xd8\xff\xe0" + random.Random(1).randbytes(900)).kind == "JPEG picture"
    assert detect.examine("नमस्ते दुनिया ".encode() * 50).kind == "text"
    assert detect.examine(b"").kind == "empty"
    assert detect.examine(b"BMW cars are fast. " * 30).kind == "text"
    picture = b"".join(bytes([k % 251, k * 7 % 256, 9]) * 60 for k in range(200))
    assert detect.examine(picture).stride in (3, 180)


def test_entropy():
    assert detect.entropy(b"aaaa") == 0
    assert detect.entropy(b"abab") == 1
    assert abs(detect.entropy(bytes(range(256))) - 8) < 1e-9


def test_cuts_survive_an_insertion():
    data = random.Random(4).randbytes(400_000)
    def pieces(d):
        ends = chunker.cuts(d).tolist()
        assert ends[-1] == len(d)
        return {d[a:b] for a, b in zip([0, *ends], ends)}
    before, after = pieces(data), pieces(b"new" + data)
    assert len(before & after) > 0.9 * len(before)


def test_parity_repairs_a_scratch():
    r = random.Random(5)
    data = r.randbytes(90_000)
    spare, sums = parity.protect(data)
    shard, stripes = parity.layout(len(data))
    assert len(spare) < 0.08 * len(data)
    for _ in range(20):
        bad = bytearray(data)
        start = r.randrange(len(data) - shard * (stripes - 1))
        size = shard * (stripes - 1)
        bad[start:start + size] = bytes(size)
        damaged, fixed = parity.repair(bad, spare, sums)
        assert damaged == fixed > 0 and bytes(bad) == data


def test_parity_admits_defeat():
    data = random.Random(6).randbytes(90_000)
    spare, sums = parity.protect(data)
    bad = bytearray(len(data))
    damaged, fixed = parity.repair(bad, spare, sums)
    assert fixed < damaged


def _brute(blocks, limit):
    fits = [sum(o[0] for o in pick) for pick in itertools.product(*blocks) if sum(o[1] for o in pick) <= limit]
    return min(fits) if fits else None


def test_budget_against_trying_everything():
    r = random.Random(8)
    for _ in range(300):
        blocks = [[(r.uniform(0, 10), r.uniform(1, 100), k) for k in range(4)] for _ in range(r.randrange(1, 5))]
        limit = r.uniform(20, 300)
        best = _brute(blocks, limit)
        picked = budget.fit(blocks, limit)
        if best is None:
            assert picked is None
            continue
        assert sum(blocks[b][k][1] for b, k in enumerate(picked)) <= limit
        seconds = sum(blocks[b][k][0] for b, k in enumerate(picked))
        hulls = [budget.frontier(b) for b in blocks]
        largest_step = max((b[0] - a[0] for h in hulls for a, b in zip(h, h[1:])), default=0)
        assert best - 1e-9 <= seconds <= best + largest_step + 1e-9


def test_dictionary_helps_short_messages():
    r = random.Random(9)
    def message():
        return (f'{{"type":"payment","status":"{r.choice(["ok", "failed"])}","amount":{r.randrange(9999)},'
                f'"currency":"INR","customer":{{"id":{r.randrange(10**6)},"city":"Delhi"}}}}').encode()
    learned = dictionary.train([message() for _ in range(300)], 2048)
    new = [message() for _ in range(50)]
    alone = sum(len(squeeze(m)) for m in new)
    shared = [squeeze(m, learned) for m in new]
    assert sum(map(len, shared)) < 0.5 * alone
    assert [expand(m, learned) for m in shared] == new
    assert expand(squeeze(b"")) == b"" and dictionary.train([]) == b""


def test_choice_follows_the_price(data):
    if len(data) < 5000:
        return
    quick, small = (engine.choose(data, engine.GOALS[g]) for g in ("quick", "smallest"))
    assert small.plan.method.pack_speed <= quick.plan.method.pack_speed
    for choice, price in ((quick, engine.GOALS["quick"]), (small, engine.GOALS["smallest"])):
        block, _ = engine.pack_block(data, choice, price)
        assert engine.decode(block, len(data)) == data
        assert len(block) <= len(data) + 1


def test_choice_for_each_kind():
    assert engine.choose(table(6000), engine.GOALS["balanced"]).plan.rewrite == "columns"
    assert engine.choose(sound(), engine.GOALS["balanced"]).plan.rewrite == "delta"
    assert engine.choose(SHAPES["random"], engine.GOALS["smallest"]).plan.method.codec == "store"
