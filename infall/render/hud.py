"""The HUD: text and simple marks drawn over the finished image, in image pixels.

Everything on the HUD is line segments: the stroke font's letters (font.py) and a few icons.
shaders/hud.vert and hud.frag draw each segment as a glowing capsule. The HUD goes on after
tone mapping and at the full image size, so it stays sharp when the black hole runs at half
resolution, and its colours are display values from 0 to 1.

Each stroke is one row of 12 float32 values:

    0-3   x0, y0, x1, y1   the segment, in image pixels from the top-left (y down)
    4     radius           half the stroke's width (px)
    5-6   glow radius (px), glow strength
    7     shadow radius    how far the dark backing reaches past the stroke (px)
    8-10  colour           display RGB
    11    fade             0 hides the stroke, 1 shows it fully

The row builders are plain numpy, so they can be tested without a window. HudLayer draws.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np
from OpenGL import GL

from . import font
from .gl import Program

HUD_FLOATS = 12

# How HUD text looks, as shares of the text's size (its cap height in pixels)
STROKE = 0.07          # stroke radius
MIN_RADIUS = 0.75      # px: no stroke is thinner than this, so small text stays solid
GLOW_RADIUS = 0.6      # how far the glow reaches past the stroke
GLOW = 0.4             # glow strength next to the stroke
SHADOW = 0.5           # how far the dark backing reaches past the stroke


def empty() -> np.ndarray:
    return np.zeros((0, HUD_FLOATS), dtype=np.float32)


def strokes(segments, radius: float, colour, fade: float = 1.0, glow_radius: float = 0.0,
            glow: float = GLOW, shadow: float = 0.0) -> np.ndarray:
    """Rows for segments given as (x0, y0, x1, y1) in pixels, all in one style."""
    segs = np.asarray(segments, dtype=np.float32).reshape(-1, 4)
    out = np.empty((len(segs), HUD_FLOATS), dtype=np.float32)
    out[:, 0:4] = segs
    out[:, 4] = radius
    out[:, 5] = glow_radius
    out[:, 6] = glow
    out[:, 7] = shadow
    out[:, 8:11] = colour
    out[:, 11] = fade
    return out


@lru_cache(maxsize=1024)
def _laid_out(text: str, size: float, align: str, tracking: float) -> np.ndarray:
    """font.layout at the origin. Most HUD strings repeat from frame to frame, so this is cached."""
    segs = font.layout(text, 0.0, 0.0, size, align, tracking)
    segs.setflags(write=False)
    return segs


def text(s: str, x: float, y: float, size: float, colour, align: str = "left", fade: float = 1.0,
         weight: float = 1.0, glow: float = GLOW, tracking: float = font.DEFAULT_TRACKING) -> np.ndarray:
    """Rows for a piece of text. (x, y) is the top of the first line: its left end, middle or
    right end for align "left", "center" or "right". size is the cap height in pixels."""
    if fade <= 0.0 or not s:
        return empty()
    segs = _laid_out(s, float(size), align, float(tracking)) + np.array([x, y, x, y], dtype=np.float32)
    return strokes(segs, max(MIN_RADIUS, STROKE * size * weight), colour, fade,
                   glow_radius=GLOW_RADIUS * size, glow=glow, shadow=SHADOW * size)


def polyline(points, size: float, colour, fade: float = 1.0, weight: float = 1.0) -> np.ndarray:
    """Rows for a chain of points (pixels), styled like text of this size."""
    p = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    segs = np.concatenate([p[:-1], p[1:]], axis=1)
    return strokes(segs, max(MIN_RADIUS, STROKE * size * weight), colour, fade,
                   glow_radius=GLOW_RADIUS * size, glow=GLOW, shadow=SHADOW * size)


# The player's ship as an icon: an arrowhead pointing up with a notch at the back, like its sprite
SHIP_ICON = np.array([(0.0, -1.0), (0.72, 0.85), (0.0, 0.4), (-0.72, 0.85), (0.0, -1.0)])


def ship_icon(x: float, y: float, size: float, colour, fade: float = 1.0) -> np.ndarray:
    """A small ship centred on (x, y); size is its height in pixels."""
    return polyline(SHIP_ICON * (size / 2.0) + (x, y), size * 0.8, colour, fade)


def bar(x: float, y: float, length: float, size: float, colour, fade: float = 1.0, weight: float = 1.0) -> np.ndarray:
    """A horizontal line from (x, y), length pixels long; size sets its thickness like text."""
    if length <= 0.0:
        return empty()
    return strokes([(x, y, x + length, y)], max(MIN_RADIUS, STROKE * size * weight), colour, fade,
                   glow_radius=GLOW_RADIUS * size, glow=GLOW, shadow=SHADOW * size)


class HudLayer:
    """Draws HUD rows into whatever framebuffer is bound (the finished 8-bit image)."""

    def __init__(self):
        self.program = Program("hud.vert", "hud.frag")
        self.vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao)
        corners = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.quad)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, corners.nbytes, corners, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
        self.instances = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.instances)
        stride = HUD_FLOATS * 4
        for loc, offset in ((1, 0), (2, 16), (3, 32)):
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(offset))
            GL.glVertexAttribDivisor(loc, 1)
        GL.glBindVertexArray(0)
        self.count = 0

    def draw(self, rows: np.ndarray, width: int, height: int) -> None:
        data = np.ascontiguousarray(rows, dtype=np.float32)
        assert data.ndim == 2 and data.shape[1] == HUD_FLOATS
        self.count = len(data)
        if not self.count:
            return
        GL.glEnable(GL.GL_BLEND)
        self.program.use()
        self.program.set("uScreen", (float(width), float(height)))
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.instances)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
        for pass_, equation in ((0, GL.GL_MIN), (1, GL.GL_MAX)):   # dark backing first, then the light
            GL.glBlendEquation(equation)
            self.program.set("uPass", pass_)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, self.count)
        GL.glBlendEquation(GL.GL_FUNC_ADD)
        GL.glBindVertexArray(0)
        GL.glDisable(GL.GL_BLEND)
