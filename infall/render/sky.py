"""The deep sky, baked once at start-up into a cube map that the black-hole shader looks up.

The smooth parts of the sky (the galaxy's band, its dust, nebulae, distant galaxies) change
slowly from one direction to the next, so they are worked out once: shaders/sky_bake.frag runs
skyColour() from shaders/sky.glsl for every texel of the six faces of a cube map. Each frame,
blackhole.frag then reads the cube map along every bent light ray, which costs one texture
lookup instead of many layers of noise. The stars are not baked (shaders/stars.glsl): they are
worked out per pixel, so they stay sharp where the lens magnifies the sky.

A cube map is six square images on the faces of a cube around the camera. A direction picks a
face by its largest component and a texel by the other two, after the OpenGL specification's
table (FACES below).
"""
from __future__ import annotations

import math

import numpy as np
from OpenGL import GL

from .gl import FullscreenPass, Program

SIZE = 2048                      # texels across each face: 0.056 degrees a texel at a face's middle, about
                                 # 1.6 pixels at 2560x1440 (1024 left fine dust lanes ~6 pixels soft)
FORMAT = GL.GL_R11F_G11F_B10F    # 4 bytes a texel, HDR but no negatives: 6 faces + mipmaps ~ 134 MB
STRIPS = 8                       # each face is baked in this many strips, so no single draw runs long

# (major axis, s axis, t axis) of each face, in GL_TEXTURE_CUBE_MAP_POSITIVE_X + i order (+X, -X,
# +Y, -Y, +Z, -Z): texel (s, t) of face i looks along major + (2s - 1) s_axis + (2t - 1) t_axis.
FACES = (
    ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
)


def texel_angle(size: int = SIZE) -> float:
    """The angle one texel spans at the middle of a face, in radians (the largest anywhere)."""
    return 2.0 * math.atan(1.0 / size)


def face_and_texel(direction, size: int = SIZE) -> tuple[int, float, float]:
    """Which face a direction falls on, and where on it (s, t in 0..1): the lookup the GPU makes."""
    d = np.asarray(direction, dtype=float)
    axis = int(np.argmax(np.abs(d)))
    face = 2 * axis + (0 if d[axis] > 0 else 1)
    major, s_axis, t_axis = (np.array(v) for v in FACES[face])
    m = abs(d[axis])
    return face, 0.5 * (float(d @ s_axis) / m + 1.0), 0.5 * (float(d @ t_axis) / m + 1.0)


class Sky:
    """The baked sky: a cube-map texture with mipmaps (self.tex), sampled with seamless edges."""

    def __init__(self, size: int = SIZE):
        self.size = size
        self.tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.tex)
        for face in range(6):
            GL.glTexImage2D(GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, FORMAT, size, size, 0,
                            GL.GL_RGB, GL.GL_FLOAT, None)
        for pname, value in ((GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR),
                             (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
                             (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE),
                             (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE),
                             (GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_EDGE)):
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, pname, value)
        GL.glEnable(GL.GL_TEXTURE_CUBE_MAP_SEAMLESS)    # filter across face edges, so no seams show
        self.bake()

    def bake(self) -> None:
        """Run sky_bake.frag over every face, then build the mipmaps."""
        program = Program("fullscreen.vert", "sky_bake.frag")
        quad = FullscreenPass()
        fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glViewport(0, 0, self.size, self.size)
        GL.glEnable(GL.GL_SCISSOR_TEST)
        program.use()
        program.set("uFaceSize", float(self.size))
        strip = -(-self.size // STRIPS)
        for face, (major, s_axis, t_axis) in enumerate(FACES):
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0,
                                      GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, self.tex, 0)
            program.set("uMajor", major)
            program.set("uAxisS", s_axis)
            program.set("uAxisT", t_axis)
            for y in range(0, self.size, strip):
                GL.glScissor(0, y, self.size, min(strip, self.size - y))
                quad.draw()
            GL.glFlush()
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glDeleteFramebuffers(1, [fbo])
        GL.glDeleteProgram(program.id)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.tex)
        GL.glGenerateMipmap(GL.GL_TEXTURE_CUBE_MAP)

    def read_face(self, face: int, level: int = 0) -> np.ndarray:
        """One face's texels as float32 (n, n, 3), row 0 at t = 0 (for checks)."""
        n = max(1, self.size >> level)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.tex)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        data = GL.glGetTexImage(GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, level, GL.GL_RGB, GL.GL_FLOAT)
        return np.frombuffer(np.asarray(data, dtype=np.float32).tobytes(), dtype=np.float32).reshape(n, n, 3)

    def delete(self) -> None:
        GL.glDeleteTextures(1, [self.tex])
