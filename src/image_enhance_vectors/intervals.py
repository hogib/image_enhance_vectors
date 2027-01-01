"""Bootstrap intervals for the scorers' summaries (score-redraw, gate-real).

A summary is made of sums and means over the frames of all clips (or pieces of video). Frames of one clip are not
independent, so the unit that is resampled is the clip: `bootstrap` draws the clips again with replacement, the
same draw for every method, and summarizes each draw as the run itself was summarized. For every number of the
summary it gives the 2.5th and 97.5th centile over the draws, and the same for the number's difference from one
method named as the reference, which is a paired difference because each draw holds the same clips for both.

With few clips an interval is rough: it says how much the number moves when other clips of the same kind are
taken, not more. It says nothing of clips of another kind.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


class Sums:
    """Per method and column: the sum and the count of the values, and the number of rows. What a summary needs."""

    def __init__(self, methods: list[str], keys: list[str], total: np.ndarray, count: np.ndarray, rows: np.ndarray):
        self.methods, self.keys = methods, keys
        self._m = {m: i for i, m in enumerate(methods)}
        self._k = {k: i for i, k in enumerate(keys)}
        self._total, self._count, self._rows = total, count, rows

    @staticmethod
    def of(rows: list[dict], skip_nan: bool, skip: tuple = ("method", "frame"), methods: list[str] | None = None,
           keys: list[str] | None = None) -> "Sums":
        """`skip_nan`: a value that reads as nan is left out (as a missing one is); else it counts, and the sum is
        nan. `methods`, `keys`: fixed orders (else: as they first appear)."""
        if methods is None:
            methods = list(dict.fromkeys(r["method"] for r in rows))
        if keys is None:
            keys = [k for k in (rows[0] if rows else {}) if k not in skip]
        mi, total = {m: i for i, m in enumerate(methods)}, np.zeros((len(methods), len(keys)))
        count, n = np.zeros((len(methods), len(keys))), np.zeros(len(methods))
        for r in rows:
            i = mi[r["method"]]
            n[i] += 1
            for j, k in enumerate(keys):
                v = r.get(k)
                if v in ("", None):
                    continue
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                if skip_nan and v != v:
                    continue
                total[i, j] += v
                count[i, j] += 1
        return Sums(methods, keys, total, count, n)

    def has(self, key: str) -> bool:
        return key in self._k

    def n(self, method: str) -> int:
        return int(self._rows[self._m[method]])

    def total(self, method: str, key: str) -> float:
        return float(self._total[self._m[method], self._k[key]])

    def mean(self, method: str, key: str) -> float:
        i, j = self._m[method], self._k[key]
        return float(self._total[i, j] / self._count[i, j]) if self._count[i, j] else float("nan")


def bootstrap(rows: list[dict], unit: str, summary_of: Callable[[Sums], list[dict]], skip_nan: bool,
              versus: str | None = "eeye", draws: int = 2000, seed: int = 0) -> list[dict]:
    """One row per (method, number of the summary): value (of the run as it is), lo and hi (95 % interval over
    `draws` resamplings of the units named by the column `unit`), and, if the method `versus` is in the run, the
    difference from it with its interval. `units` is how many units there were."""
    names = list(dict.fromkeys(r[unit] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    skip = ("method", "frame", unit)
    keys = [k for k in rows[0] if k not in skip]
    per = [Sums.of([r for r in rows if r[unit] == u], skip_nan, skip, methods, keys) for u in names]
    total, count = np.stack([s._total for s in per]), np.stack([s._count for s in per])
    n = np.stack([s._rows for s in per])

    def numbers(weights: np.ndarray) -> dict:
        s = Sums(methods, keys, np.tensordot(weights, total, 1), np.tensordot(weights, count, 1),
                 np.tensordot(weights, n, 1))
        out = {}
        for row in summary_of(s):
            for k, v in row.items():
                if k != "method" and isinstance(v, (int, float)):
                    out[(row["method"], k)] = float(v)
        return out

    actual = numbers(np.ones(len(names)))
    rng = np.random.default_rng(seed)
    drawn = [numbers(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)).astype(float))
             for _ in range(draws)]
    span = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5])) if np.isfinite(v).any() else (float("nan"),) * 2
    out = []
    for (method, key), value in actual.items():
        lo, hi = span(np.array([d.get((method, key), np.nan) for d in drawn]))
        row = {"method": method, "number": key, "value": value, "lo": lo, "hi": hi, "units": len(names),
               "draws": draws}
        if versus in methods and (versus, key) in actual:
            diff = np.array([d.get((method, key), np.nan) - d.get((versus, key), np.nan) for d in drawn])
            row.update(versus=versus, diff=value - actual[(versus, key)], diff_lo=span(diff)[0], diff_hi=span(diff)[1])
        out.append(row)
    return out


def markdown(table: list[dict], numbers: list[tuple[str, str]], digits: int = 3) -> str:
    """`numbers`: (column of the summary, heading). Each cell: value [lo, hi]."""
    by = {(r["method"], r["number"]): r for r in table}
    methods = list(dict.fromkeys(r["method"] for r in table))
    lines = ["| method | " + " | ".join(h for _, h in numbers) + " |", "|---|" + "---|" * len(numbers)]
    for m in methods:
        cells = []
        for key, _ in numbers:
            r = by.get((m, key))
            cells.append("" if r is None or r["value"] != r["value"] else
                         f"{r['value']:.{digits}f} [{r['lo']:.{digits}f}, {r['hi']:.{digits}f}]")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    first = table[0] if table else {"units": 0, "draws": 0}
    return "\n".join(lines) + (f"\n\nIn brackets: 95 % bootstrap interval, {first['units']} clips or pieces drawn "
                               f"again with replacement {first['draws']} times, the same draw for every method.\n")


def markdown_versus(table: list[dict], numbers: list[tuple[str, str]], digits: int = 3) -> str:
    """Each method's paired difference from the reference method: difference [lo, hi]; '*' where the interval
    leaves out 0."""
    rows = [r for r in table if "versus" in r and r["method"] != r["versus"]]
    if not rows:
        return ""
    by = {(r["method"], r["number"]): r for r in rows}
    lines = [f"Difference from `{rows[0]['versus']}` (same clips or pieces in every draw):", "",
             "| method | " + " | ".join(h for _, h in numbers) + " |", "|---|" + "---|" * len(numbers)]
    for m in dict.fromkeys(r["method"] for r in rows):
        cells = []
        for key, _ in numbers:
            r = by.get((m, key))
            if r is None or r["diff"] != r["diff"]:
                cells.append("")
                continue
            mark = " *" if r["diff_lo"] > 0 or r["diff_hi"] < 0 else ""
            cells.append(f"{r['diff']:+.{digits}f} [{r['diff_lo']:+.{digits}f}, {r['diff_hi']:+.{digits}f}]{mark}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
