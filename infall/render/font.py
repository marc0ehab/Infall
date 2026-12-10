"""The stroke font: every letter is a handful of straight line segments.

Infall ships no font file. The HUD, the title and the menus draw their text as line
segments, and the renderer turns each segment into a glowing capsule (a line with round
ends), like the neon outlines of the ships. This module holds the glyph data and works
out where the segments go for a piece of text. It knows nothing about OpenGL.

Glyph units: x goes right and y goes down. y = 0 is the top of a capital, y = 1 is the
baseline, so the cap height is 1. Round shapes are built from 45-degree chamfered
corners, all with the same size (CHAMFER), so the whole font reads as one family.

At build time every glyph's segments are cleaned up: they are cut wherever one segment
ends on, or crosses, another, so touching segments share exactly the same end point, and
duplicates are dropped.
"""
from __future__ import annotations

import numpy as np

# --- The numbers that set how the font looks ---------------------------------------------
CAP_HEIGHT = 1.0           # glyph units from the top of a capital to the baseline
SPACE_WIDTH = 0.45         # what a space advances, before tracking
CHAMFER = 0.15             # size of every 45-degree corner cut (round shapes are built from these)
TERMINAL = 0.27            # how far an open end (C, G, S, 2, 5, ...) stops short of the corner, from the top or bottom
DIGIT_WIDTH = 0.58         # ink width shared by all digits, so numbers don't jitter as they change
DEFAULT_TRACKING = 0.22    # gap between glyphs, as a fraction of the size
DEFAULT_LINE_HEIGHT = 1.7  # distance between the tops of two lines, as a multiple of the size
TOP_LIMIT = -0.1           # nothing goes above this y
DESCENT_LIMIT = 1.25       # nothing goes below this y
DECIMALS = 4               # coordinates are rounded to this many decimals so shared end points match exactly
_EPS = 1e-6                # "lies on" tolerance used while cutting segments

Segment = tuple[float, float, float, float]
Point = tuple[float, float]


def _r(v: float) -> float:
    return round(float(v), DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0


def _on_interior(p: Point, a: Point, b: Point) -> bool:
    """True if p lies on the segment a-b, strictly between its ends."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    apx, apy = p[0] - a[0], p[1] - a[1]
    length2 = abx * abx + aby * aby
    if abs(abx * apy - aby * apx) > _EPS * length2 ** 0.5:
        return False
    dot = abx * apx + aby * apy
    return _EPS < dot < length2 - _EPS


def _crossing(a: Point, b: Point, c: Point, d: Point) -> Point | None:
    """The point where a-b and c-d cross, if it is strictly inside both."""
    r = (b[0] - a[0], b[1] - a[1])
    s = (d[0] - c[0], d[1] - c[1])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    qp = (c[0] - a[0], c[1] - a[1])
    t = (qp[0] * s[1] - qp[1] * s[0]) / den
    u = (qp[0] * r[1] - qp[1] * r[0]) / den
    if _EPS < t < 1 - _EPS and _EPS < u < 1 - _EPS:
        return (_r(a[0] + t * r[0]), _r(a[1] + t * r[1]))
    return None


def _build(char: str, width: float, paths: list[list[Point]]) -> tuple[Segment, ...]:
    """Turn a glyph's polylines into clean segments (see the module docstring)."""
    raw: list[tuple[Point, Point]] = []
    for path in paths:
        pts = [(_r(x), _r(y)) for x, y in path]
        raw.extend((a, b) for a, b in zip(pts, pts[1:]) if a != b)

    cuts: list[set[Point]] = [set() for _ in raw]
    for i, (a, b) in enumerate(raw):
        for j, (c, d) in enumerate(raw):
            if i == j:
                continue
            for p in (c, d):
                if _on_interior(p, a, b):
                    cuts[i].add(p)
            if i < j:
                p = _crossing(a, b, c, d)
                if p is not None:
                    cuts[i].add(p)
                    cuts[j].add(p)

    out: list[Segment] = []
    seen: set[tuple[Point, Point]] = set()
    for (a, b), extra in zip(raw, cuts):
        along = sorted(extra, key=lambda p: (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2)
        chain = [a, *along, b]
        for p, q in zip(chain, chain[1:]):
            key = (p, q) if p <= q else (q, p)
            if p != q and key not in seen:
                seen.add(key)
                out.append((p[0], p[1], q[0], q[1]))

    if out:
        xs = [v for s in out for v in (s[0], s[2])]
        ys = [v for s in out for v in (s[1], s[3])]
        if min(xs) != 0.0 or max(xs) != _r(width):
            raise ValueError(f"glyph {char!r}: x runs {min(xs)}..{max(xs)}, expected 0..{width}")
        if min(ys) < TOP_LIMIT or max(ys) > DESCENT_LIMIT:
            raise ValueError(f"glyph {char!r}: y runs {min(ys)}..{max(ys)}, outside the allowed band")
    return tuple(out)


def _definitions() -> dict[str, tuple[float, list[list[Point]]]]:
    """Every glyph as (ink width, list of polylines), before cleaning."""
    c, t, D = CHAMFER, TERMINAL, DIGIT_WIDTH

    def ring(x0: float, y0: float, x1: float, y1: float) -> list[Point]:
        """A box with its four corners cut, as a closed polyline."""
        return [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1),
                (x0 + c, y1), (x0, y1 - c), (x0, y0 + c), (x0 + c, y0)]

    d: dict[str, tuple[float, list[list[Point]]]] = {}

    # ---- letters ----
    w = 0.62
    d["A"] = (w, [[(0, 1), (0, c), (c, 0), (w - c, 0), (w, c), (w, 1)], [(0, .55), (w, .55)]])
    w = 0.6
    d["B"] = (w, [[(0, 0), (0, 1)],
                  [(0, 0), (w - c, 0), (w, c), (w, .5 - c), (w - c, .5), (0, .5)],
                  [(w - c, .5), (w, .5 + c), (w, 1 - c), (w - c, 1), (0, 1)]])
    d["C"] = (w, [[(w, t), (w, c), (w - c, 0), (c, 0), (0, c), (0, 1 - c), (c, 1), (w - c, 1),
                   (w, 1 - c), (w, 1 - t)]])
    d["D"] = (w, [[(0, 0), (w - c, 0), (w, c), (w, 1 - c), (w - c, 1), (0, 1), (0, 0)]])
    w = 0.55
    d["E"] = (w, [[(w, 0), (0, 0), (0, 1), (w, 1)], [(0, .5), (.44, .5)]])
    d["F"] = (w, [[(w, 0), (0, 0), (0, 1)], [(0, .5), (.44, .5)]])
    w = 0.64
    d["G"] = (w, [[(w, t), (w, c), (w - c, 0), (c, 0), (0, c), (0, 1 - c), (c, 1), (w - c, 1),
                   (w, 1 - c), (w, .55), (.34, .55)]])
    w = 0.6
    d["H"] = (w, [[(0, 0), (0, 1)], [(w, 0), (w, 1)], [(0, .5), (w, .5)]])
    w = 0.36
    d["I"] = (w, [[(0, 0), (w, 0)], [(0, 1), (w, 1)], [(w / 2, 0), (w / 2, 1)]])
    w = 0.5
    d["J"] = (w, [[(w, 0), (w, 1 - c), (w - c, 1), (c, 1), (0, 1 - c), (0, .7)]])
    w = 0.6
    d["K"] = (w, [[(0, 0), (0, 1)], [(w, 0), (0, .55), (w, 1)]])
    w = 0.5
    d["L"] = (w, [[(0, 0), (0, 1), (w, 1)]])
    w = 0.82
    d["M"] = (w, [[(0, 1), (0, 0), (w / 2, .6), (w, 0), (w, 1)]])
    w = 0.62
    d["N"] = (w, [[(0, 1), (0, 0), (w, 1), (w, 0)]])
    d["O"] = (w, [ring(0, 0, w, 1)])
    w = 0.58
    d["P"] = (w, [[(0, 1), (0, 0), (w - c, 0), (w, c), (w, .55 - c), (w - c, .55), (0, .55)]])
    w = 0.62
    d["Q"] = (w, [ring(0, 0, w, 1), [(.34, .62), (w, 1.15)]])
    w = 0.6
    d["R"] = (w, [[(0, 1), (0, 0), (w - c, 0), (w, c), (w, .55 - c), (w - c, .55), (0, .55)],
                  [(.25, .55), (w, 1)]])
    w = 0.58
    d["S"] = (w, [[(w, t), (w, c), (w - c, 0), (c, 0), (0, c), (0, .5 - c), (c, .5), (w - c, .5),
                   (w, .5 + c), (w, 1 - c), (w - c, 1), (c, 1), (0, 1 - c), (0, 1 - t)]])
    w = 0.62
    d["T"] = (w, [[(0, 0), (w, 0)], [(w / 2, 0), (w / 2, 1)]])
    d["U"] = (w, [[(0, 0), (0, 1 - c), (c, 1), (w - c, 1), (w, 1 - c), (w, 0)]])
    w = 0.64
    d["V"] = (w, [[(0, 0), (w / 2, 1), (w, 0)]])
    w = 0.85
    d["W"] = (w, [[(0, 0), (w / 4, 1), (w / 2, .45), (w * .75, 1), (w, 0)]])
    w = 0.62
    d["X"] = (w, [[(0, 0), (w, 1)], [(w, 0), (0, 1)]])
    d["Y"] = (w, [[(0, 0), (w / 2, .5), (w, 0)], [(w / 2, .5), (w / 2, 1)]])
    w = 0.58
    d["Z"] = (w, [[(0, 0), (w, 0), (0, 1), (w, 1)]])

    # ---- digits (all DIGIT_WIDTH wide) ----
    w = D
    d["0"] = (w, [ring(0, 0, w, 1), [(c, 1), (w - c, 0)]])  # the slash tells it from O
    d["1"] = (w, [[(0, .27), (.33, 0), (.33, 1)], [(.08, 1), (w, 1)]])  # flag on top, foot below
    d["2"] = (w, [[(0, t), (0, c), (c, 0), (w - c, 0), (w, c), (w, .38), (0, 1), (w, 1)]])
    d["3"] = (w, [[(0, c), (c, 0), (w - c, 0), (w, c), (w, .5 - c), (w - c, .5), (.2, .5)],
                  [(w - c, .5), (w, .5 + c), (w, 1 - c), (w - c, 1), (c, 1), (0, 1 - c)]])
    d["4"] = (w, [[(.42, 1), (.42, 0), (0, .7), (w, .7)]])
    d["5"] = (w, [[(w, 0), (0, 0), (0, .48), (w - c, .48), (w, .48 + c), (w, 1 - c), (w - c, 1),
                   (c, 1), (0, 1 - c), (0, 1 - t)]])
    d["6"] = (w, [[(w, c), (w - c, 0), (c, 0), (0, c), (0, 1 - c), (c, 1), (w - c, 1), (w, 1 - c),
                   (w, .45 + c), (w - c, .45), (0, .45)]])
    d["7"] = (w, [[(0, 0), (w, 0), (.2, 1)]])
    d["8"] = (w, [ring(0, 0, w, .5), ring(0, .5, w, 1)])
    d["9"] = (w, [[(0, 1 - c), (c, 1), (w - c, 1), (w, 1 - c), (w, c), (w - c, 0), (c, 0), (0, c),
                   (0, .55 - c), (c, .55), (w, .55)]])

    # ---- punctuation and symbols ----
    dot = 0.12  # length of the little stroke that stands for a dot
    d["."] = (0.0, [[(0, 1 - dot), (0, 1)]])
    d[","] = (0.12, [[(.12, .88), (.12, 1), (0, 1.2)]])
    d[":"] = (0.0, [[(0, .3), (0, .3 + dot)], [(0, 1 - dot), (0, 1)]])
    d[";"] = (0.12, [[(.12, .3), (.12, .3 + dot)], [(.12, .88), (.12, 1), (0, 1.2)]])
    d["!"] = (0.0, [[(0, 0), (0, .68)], [(0, 1 - dot), (0, 1)]])
    w = 0.55
    d["?"] = (w, [[(0, c), (c, 0), (w - c, 0), (w, c), (w, .3), (w - c, .45), (w / 2, .45), (w / 2, .7)],
                  [(w / 2, 1 - dot), (w / 2, 1)]])
    d["-"] = (0.4, [[(0, .5), (.4, .5)]])
    d["+"] = (0.5, [[(0, .5), (.5, .5)], [(.25, .25), (.25, .75)]])
    d["="] = (0.45, [[(0, .38), (.45, .38)], [(0, .62), (.45, .62)]])
    d["/"] = (0.45, [[(0, 1), (.45, 0)]])
    d["\\"] = (0.45, [[(0, 0), (.45, 1)]])
    d["("] = (c, [[(c, -.05), (0, .1), (0, .9), (c, 1.05)]])
    d[")"] = (c, [[(0, -.05), (c, .1), (c, .9), (0, 1.05)]])
    d["["] = (0.18, [[(.18, -.05), (0, -.05), (0, 1.05), (.18, 1.05)]])
    d["]"] = (0.18, [[(0, -.05), (.18, -.05), (.18, 1.05), (0, 1.05)]])
    d["<"] = (0.4, [[(.4, .2), (0, .5), (.4, .8)]])
    d[">"] = (0.4, [[(0, .2), (.4, .5), (0, .8)]])
    d["'"] = (0.0, [[(0, 0), (0, .28)]])
    d['"'] = (0.2, [[(0, 0), (0, .28)], [(.2, 0), (.2, .28)]])
    w = 0.7
    ring_w = 2 * c  # a percent ring is a diamond: the smallest shape the chamfer allows
    d["%"] = (w, [[(0, 1), (w, 0)],
                  [(c, 0), (ring_w, c), (c, ring_w), (0, c), (c, 0)],
                  [(w - c, 1 - ring_w), (w, 1 - c), (w - c, 1), (w - ring_w, 1 - c), (w - c, 1 - ring_w)]])
    d["#"] = (0.62, [[(.18, 0), (.18, 1)], [(.44, 0), (.44, 1)], [(0, .33), (.62, .33)], [(0, .67), (.62, .67)]])
    d["*"] = (0.38, [[(.19, .08), (.19, .52)], [(0, .19), (.38, .41)], [(0, .41), (.38, .19)]])
    d["_"] = (0.6, [[(0, 1.1), (0.6, 1.1)]])
    w = 0.7
    d["&"] = (w, [[(w, 1), (.15, .45), (.15, .15), (.3, 0), (.4, 0), (.55, .15), (.55, .3), (0, .75),
                   (0, .85), (c, 1), (.4, 1), (w, .6)]])
    w = 0.85
    d["@"] = (w, [[(w, .78), (w, c), (w - c, 0), (c, 0), (0, c), (0, 1 - c), (c, 1), (w - .1, 1)],
                  [(.58, .3), (.28, .3), (.28, .7), (.58, .7), (.58, .3), (.58, .78), (w, .78)]])
    w = 0.58
    d["$"] = (w, [[(w / 2, -.08), (w / 2, 1.08)],
                  [(w, t), (w, c), (w - c, 0), (c, 0), (0, c), (0, .5 - c), (c, .5), (w - c, .5),
                   (w, .5 + c), (w, 1 - c), (w - c, 1), (c, 1), (0, 1 - c), (0, 1 - t)]])
    d["^"] = (0.4, [[(0, .3), (.2, 0), (.4, .3)]])
    d["~"] = (0.55, [[(0, .55), (.14, .4), (.41, .6), (.55, .45)]])
    d["|"] = (0.0, [[(0, -.05), (0, 1.1)]])
    d["{"] = (0.3, [[(.3, -.05), (.15, .1), (.15, .35), (0, .5), (.15, .65), (.15, .9), (.3, 1.05)]])
    d["}"] = (0.3, [[(0, -.05), (.15, .1), (.15, .35), (.3, .5), (.15, .65), (.15, .9), (0, 1.05)]])
    d["`"] = (0.16, [[(0, 0), (.16, .16)]])
    d["×"] = (0.4, [[(0, .3), (.4, .7)], [(.4, .3), (0, .7)]])  # multiplication sign
    return d


_DEFS = _definitions()

GLYPHS: dict[str, tuple[Segment, ...]] = {" ": ()}
WIDTHS: dict[str, float] = {" ": SPACE_WIDTH}
for _ch, (_w, _paths) in _DEFS.items():
    GLYPHS[_ch] = _build(_ch, _w, _paths)
    WIDTHS[_ch] = _r(_w)
del _ch, _w, _paths

_ARRAYS = {ch: np.asarray(segs, dtype=np.float64).reshape(-1, 4) for ch, segs in GLYPHS.items()}


def _key(ch: str) -> str:
    """The GLYPHS key a character draws as: itself, its capital, or '?'."""
    if ch in GLYPHS:
        return ch
    up = ch.upper()
    return up if len(up) == 1 and up in GLYPHS else "?"


def glyph(ch: str) -> tuple[Segment, ...]:
    """The segments of a character in glyph units. Lowercase gives the capital; unknown gives '?'."""
    return GLYPHS[_key(ch)]


def _line_width(line: str, size: float, tracking: float) -> float:
    if not line:
        return 0.0
    return sum((WIDTHS[_key(ch)] + tracking) * size for ch in line) - tracking * size


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").split("\n")


def measure(text: str, size: float, tracking: float = DEFAULT_TRACKING) -> float:
    """The width of the widest line of text, in output units."""
    return max(_line_width(line, size, tracking) for line in _lines(text))


def layout(text: str, x: float, y: float, size: float, align: str = "left",
           tracking: float = DEFAULT_TRACKING, line_height: float = DEFAULT_LINE_HEIGHT) -> np.ndarray:
    """The segments for the whole text, as an (n, 4) float32 array of (x0, y0, x1, y1), y down.

    (x, y) is the top of the first line: its left end, middle or right end for align
    "left", "center" or "right". Each line is aligned on its own. "\\n" starts a new line
    line_height * size lower.
    """
    if align not in ("left", "center", "right"):
        raise ValueError(f"align must be 'left', 'center' or 'right', not {align!r}")
    pieces: list[np.ndarray] = []
    for i, line in enumerate(_lines(text)):
        width = _line_width(line, size, tracking)
        pen = x - {"left": 0.0, "center": width / 2, "right": width}[align]
        top = y + i * line_height * size
        for ch in line:
            key = _key(ch)
            arr = _ARRAYS[key]
            if len(arr):
                pieces.append(arr * size + np.array([pen, top, pen, top]))
            pen += (WIDTHS[key] + tracking) * size
    if not pieces:
        return np.zeros((0, 4), dtype=np.float32)
    return np.concatenate(pieces).astype(np.float32)
