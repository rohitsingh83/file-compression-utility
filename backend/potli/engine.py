"""The methods, what each costs, and the choice between them."""
import math
import struct
from dataclasses import dataclass, field

from . import bwt, lz4, lzr, mix, transform
from .bits import CorruptData
from .detect import Facts, examine

MB = 1e6
SAMPLE = 48 * 1024


@dataclass(frozen=True)
class Method:
    id: int
    name: str
    codec: str
    effort: int
    pack_speed: float  # bytes per second on one core, from tools/benchmark.py
    unpack_speed: float


METHODS = [
    Method(0, "Store", "store", 0, 2000 * MB, 2000 * MB),
    Method(1, "LZ4", "lz4", 0, 110 * MB, 230 * MB),
    Method(2, "LZ + rANS, quick", "lzr", 1, 11 * MB, 165 * MB),
    Method(3, "LZ + rANS", "lzr", 5, 6.6 * MB, 190 * MB),
    Method(4, "LZ + rANS, best path", "lzr", 9, 1.1 * MB, 190 * MB),
    Method(5, "BWT", "bwt", 0, 4.6 * MB, 4.7 * MB),
    Method(6, "Context mixing", "mix", 0, 0.35 * MB, 0.38 * MB),
]

# A goal is one number: the price of a byte, in seconds. If a byte costs nothing, be quick.
# If it costs a lot, take the time to save it. A real connection sets its own price.
GOALS = {"quick": 1 / (5 * MB), "balanced": 1 / (0.2 * MB), "smallest": math.inf}


@dataclass(frozen=True)
class Plan:
    method: Method
    rewrite: str = ""  # "", "delta" or "columns"
    argument: tuple = ()

    @property
    def label(self) -> str:
        names = {"": "", "delta": " on differences", "columns": " on columns"}
        return self.method.name + names[self.rewrite]


@dataclass
class Trial:
    plan: Plan
    size: float  # expected bytes for the whole block
    seconds: float  # expected time to pack and unpack it


@dataclass
class Choice:
    facts: Facts
    trials: list[Trial] = field(default_factory=list)
    plan: Plan = Plan(METHODS[0])


def _apply(plan: Plan, data) -> tuple[bytes, bool]:
    if plan.rewrite == "delta":
        return transform.delta(data, *plan.argument), True
    if plan.rewrite == "columns":
        table = transform.columns(data, *plan.argument)
        if table is not None:
            return table, True
    return data, False


def encode(data, plan: Plan, stride: int = 0) -> bytes:
    """Packs one block. The first byte names the method and rewrite, then the inner size."""
    codec = plan.method.codec
    if codec != "store":
        body, changed = _apply(plan, data)
        if codec == "lz4":
            packed = lz4.compress(body)
        elif codec == "lzr":
            packed = lzr.compress(body, plan.method.effort)
        elif codec == "bwt":
            packed = bwt.compress(body)
        else:
            packed = mix.compress(body, 0 if changed else stride)
        if len(packed) + 5 < len(data):
            rewrite = {"": 0, "delta": 1, "columns": 2}[plan.rewrite] if changed else 0
            return struct.pack("<BI", plan.method.id | rewrite << 4, len(body)) + packed
    return b"\0" + bytes(data)


def decode(block, size: int) -> bytes:
    if len(block) < 1:
        raise CorruptData("empty block")
    method, rewrite = block[0] & 15, block[0] >> 4
    if method == 0:
        out = bytes(block[1:])
    else:
        if len(block) < 5 or method >= len(METHODS):
            raise CorruptData("damaged block")
        inner = struct.unpack("<I", block[1:5])[0]
        if inner > 2 * size + (1 << 16):  # a rewrite never grows data this much
            raise CorruptData("damaged block")
        unpack = {"lz4": lz4, "lzr": lzr, "bwt": bwt, "mix": mix}[METHODS[method].codec]
        out = unpack.decompress(block[5:], inner)
        if rewrite == 1:
            out = transform.undo_delta(out)
        elif rewrite == 2:
            out = transform.undo_columns(out)
        elif rewrite:
            raise CorruptData("damaged block")
    if len(out) != size:
        raise CorruptData("a block has the wrong size")
    return out


def sample_of(data) -> bytes:
    """Three slices from across the block, so one odd corner does not decide."""
    n = len(data)
    if n <= SAMPLE:
        return bytes(data)
    part = SAMPLE // 3
    return b"".join(bytes(data[at & ~3:(at & ~3) + part]) for at in (0, (n - part) // 2, n - part))


def candidates(facts: Facts) -> list[Plan]:
    plans = [Plan(m) for m in METHODS]
    rewrite = None
    if facts.separator:
        rewrite = ("columns", (facts.separator,))
    elif facts.delta:
        rewrite = ("delta", facts.delta)
    if rewrite:
        plans += [Plan(m, *rewrite) for m in METHODS[2:]]
    return sorted(plans, key=lambda p: 1 / p.method.pack_speed + 1 / p.method.unpack_speed)


def choose(data, price: float, workers: int = 1, name: str = "",
           slowest: float = 0.0) -> Choice:
    """Tries methods on a small sample, quickest first, and keeps the lowest total time:

        time to pack + time to unpack + bytes x price

    A method whose running time alone is worse than the best total so far cannot win, so it
    is not tried. To meet a size limit, all methods that pack at `slowest` bytes per second or
    more are measured instead.
    """
    facts = examine(data, name)
    choice = Choice(facts)
    n = len(data)
    sample = sample_of(data)
    if facts.packed or n < 32:
        # Check instead of trusting the label: some "compressed" files still have slack.
        if n < 32 or len(lz4.compress(sample)) > 0.97 * len(sample):
            choice.trials.append(Trial(choice.plan, n + 1, 0.0))
            return choice
    # Slices are cut in the middle of rows, so test the rewrite on one unbroken slice too.
    whole = bytes(data[:SAMPLE]) if facts.separator else sample
    best = math.inf
    for plan in candidates(facts):
        m = plan.method
        seconds = n * (1 / m.pack_speed + 1 / m.unpack_speed) / workers
        if slowest:
            if m.pack_speed < slowest:
                continue
        elif price != math.inf and seconds >= best:
            break
        if m.id == 0:
            size = n + 1.0
        else:
            piece = whole if facts.separator else sample
            size = max(6.0, len(encode(piece, plan, facts.stride)) / len(piece) * n)
        choice.trials.append(Trial(plan, size, seconds))
        total = size if price == math.inf else size * price + seconds
        if total < best:
            best, choice.plan = total, plan
    return choice


def pack_block(data, choice: Choice, price: float) -> tuple[bytes, Plan]:
    """Packs with the chosen plan. When size is all that matters, runs close rivals in full."""
    plans = [choice.plan]
    if price == math.inf and len(choice.trials) > 1:
        ranked = sorted(choice.trials, key=lambda t: t.size)
        plans = [t.plan for t in ranked[:3] if t.size <= 1.05 * ranked[0].size]
    packed = [(encode(data, plan, choice.facts.stride), k) for k, plan in enumerate(plans)]
    block, k = min(packed, key=lambda p: (len(p[0]), p[1]))
    return block, plans[k] if block[0] else Plan(METHODS[0])
