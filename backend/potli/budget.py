"""Meets a size limit in the least time: a multiple-choice knapsack.

Every block offers several (seconds, bytes) options and we must pick one from each block, so
that the bytes add up to at most the limit and the seconds are as few as possible.
"""
import numpy as np

from .heap import pop, push


def frontier(options: list[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    """The options worth considering, from quickest to smallest: the lower convex hull.

    An option is dropped if another is both quicker and smaller, or if a mix of its two
    neighbours would be better. What remains saves fewer bytes per second at every step.
    """
    hull: list[tuple[float, float, int]] = []
    for point in sorted(options):
        if hull and point[1] >= hull[-1][1]:
            continue
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (a[1] - b[1]) * (point[0] - a[0]) <= (a[1] - point[1]) * (b[0] - a[0]):
                hull.pop()
            else:
                break
        hull.append(point)
    return hull


def fit(blocks: list[list[tuple[float, float, int]]], limit: float) -> list[int] | None:
    """Starts with the quickest option everywhere, then buys bytes where they are cheapest.

    A heap holds the next step of each block by bytes saved per second. Because every hull
    is convex, the best deal overall is always one of those steps. The answer is at most one
    step away from the true optimum. Returns the chosen option ids, or None if nothing fits.
    """
    hulls = [frontier(options) for options in blocks]
    at = [0] * len(hulls)
    total = sum(h[0][1] for h in hulls)
    keys = np.zeros(len(hulls) + 2)
    vals = np.zeros(len(hulls) + 2, dtype=np.int64)
    waiting = 0

    def offer(block: int) -> None:
        nonlocal waiting
        hull, k = hulls[block], at[block]
        if k + 1 < len(hull):
            saved = hull[k][1] - hull[k + 1][1]
            seconds = hull[k + 1][0] - hull[k][0]
            waiting = push(keys, vals, waiting, -saved / max(seconds, 1e-12), block)

    for block in range(len(hulls)):
        offer(block)
    while total > limit:
        if not waiting:
            return None
        _, block, waiting = pop(keys, vals, waiting)
        total -= hulls[block][at[block]][1] - hulls[block][at[block] + 1][1]
        at[block] += 1
        offer(block)
    return [hulls[b][k][2] for b, k in enumerate(at)]
