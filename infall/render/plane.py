"""The play plane as a texture: everything in the game, drawn from straight above.

The black-hole shader reads this texture wherever a light ray crosses the plane y = 0, so
whatever is drawn here is seen through the hole's lensing. Sprites are instanced quads (one
draw call for all of them); their shapes are signed distance functions (shaders/sprite.frag).
The texture is RGBA16F so glowing things can be brighter than white for the bloom, and it
has mipmaps because the camera sees it at an angle.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
from OpenGL import GL

from .gl import Program, Target

INSTANCE_FLOATS = 15        # floats in a sprite's row (scene.py lists them)


@dataclass(frozen=True)
class Inset:
    """Sprite rows drawn from straight above into a square box on the HDR frame, not on the
    plane, so nothing bends them (the hangar's ship). They go in before the bloom, so they glow
    like everything else. rows are centred on (0, 0) with +z up the screen; half is the world
    units from the box's centre to its edges; box is (left, top, size) in image pixels, counted
    from the top-left."""
    rows: np.ndarray
    half: float
    box: tuple[float, float, float]


class PlaneLayer:
    def __init__(self, size: int = 4096, half: float = 64.0, anisotropy: float = 8.0):
        self.size = size
        self.half = half                       # world units covered: -half..half in x and z
        self.target = Target(size, size, mipmaps=True, anisotropy=anisotropy)
        self.program = Program("sprite.vert", "sprite.frag")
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
        stride = INSTANCE_FLOATS * 4
        for loc, count, offset in ((1, 4, 0), (2, 2, 16), (3, 4, 24), (4, 2, 40), (5, 3, 48)):
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, count, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(offset))
            GL.glVertexAttribDivisor(loc, 1)
        GL.glBindVertexArray(0)
        self.count = 0

    @property
    def texels_per_unit(self) -> float:
        return self.size / (2.0 * self.half)

    def draw(self, instances: np.ndarray) -> None:
        """Clear the plane, draw every sprite in order (later ones on top), rebuild the mipmaps."""
        data = np.ascontiguousarray(instances, dtype=np.float32)
        assert data.ndim == 2 and data.shape[1] == INSTANCE_FLOATS
        self.count = len(data)
        self.target.bind()
        GL.glClearColor(0.0, 0.0, 0.0, 0.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        self.draw_sprites(data, self.half)
        self.target.build_mipmaps()

    def draw_sprites(self, instances: np.ndarray, half: float) -> None:
        """Draw sprite rows over whatever framebuffer and viewport are bound, -half..half world
        units across it, blended premultiplied "over". Blending is off again afterwards."""
        data = np.ascontiguousarray(instances, dtype=np.float32)
        assert data.ndim == 2 and data.shape[1] == INSTANCE_FLOATS
        if not len(data):
            return
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendEquation(GL.GL_FUNC_ADD)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)   # premultiplied "over"
        self.program.use()
        self.program.set("uPlaneHalf", float(half))
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.instances)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, len(data))
        GL.glBindVertexArray(0)
        GL.glDisable(GL.GL_BLEND)
