"""Small OpenGL helpers: windows, shader programs, render targets, textures, GPU timers.

Everything here is OpenGL 3.3 core, the version the game targets.
"""
from __future__ import annotations

import os
import pathlib
import sys

import glfw
import numpy as np
from OpenGL import GL

SHADERS = pathlib.Path(__file__).resolve().parent / "shaders"

# NVIDIA's Optimus reads SHIM_MCCOMPAT as a window's OpenGL context is made, and this value runs the
# program on the NVIDIA card of a laptop that also has Intel graphics; nothing else reads it. Checked
# 10-12-2026: Intel without it, NVIDIA with it, even when set only after glfw.init().
NVIDIA_GPU = "0x800000001"

# GL_EXT_texture_filter_anisotropic (core only from 4.6, but every desktop GPU has it)
TEXTURE_MAX_ANISOTROPY = 0x84FE
MAX_TEXTURE_MAX_ANISOTROPY = 0x84FF


def open_window(title: str, width: int, height: int, visible: bool = True, fullscreen: bool = False):
    """An OpenGL 3.3 core window whose context is made current. glfw.init() must have run.
    On Windows it asks for the NVIDIA card, unless SHIM_MCCOMPAT is already set, so a run can
    still pick a GPU."""
    if sys.platform == "win32":
        os.environ.setdefault("SHIM_MCCOMPAT", NVIDIA_GPU)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
    glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
    if fullscreen and visible:
        monitor = glfw.get_primary_monitor()
        mode = glfw.get_video_mode(monitor)
        window = glfw.create_window(mode.size.width, mode.size.height, title, monitor, None)
    else:
        window = glfw.create_window(width, height, title, None, None)
    if not window:
        raise SystemExit("could not open an OpenGL 3.3 window")
    glfw.make_context_current(window)
    return window


def gl_info() -> str:
    return f"{GL.glGetString(GL.GL_RENDERER).decode()} | OpenGL {GL.glGetString(GL.GL_VERSION).decode()}"


def has_extension(name: str) -> bool:
    count = int(GL.glGetIntegerv(GL.GL_NUM_EXTENSIONS))
    return any(GL.glGetStringi(GL.GL_EXTENSIONS, i).decode() == name for i in range(count))


def shader_source(path: pathlib.Path) -> str:
    """A shader's text with each `#include "name"` line replaced by that file from the same
    folder (one level deep). `#line` marks keep compile errors pointing at the right line: an
    error in the n-th included file is reported as source n."""
    out = []
    files = 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("#include"):
            name = stripped.split('"')[1]
            files += 1
            out.append(f"#line 1 {files}")
            out.append((path.parent / name).read_text(encoding="utf-8"))
            out.append(f"#line {number + 1} 0")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def compile_shader(kind: int, path: pathlib.Path) -> int:
    shader = GL.glCreateShader(kind)
    GL.glShaderSource(shader, shader_source(path))
    GL.glCompileShader(shader)
    if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(shader)
        log = log.decode(errors="replace") if isinstance(log, bytes) else str(log)
        raise RuntimeError(f"{path.name} failed to compile:\n{log}")
    return shader


class Program:
    """A vertex + fragment shader pair from the shaders folder, with cached uniform lookups."""

    def __init__(self, vert: str, frag: str):
        vs = compile_shader(GL.GL_VERTEX_SHADER, SHADERS / vert)
        fs = compile_shader(GL.GL_FRAGMENT_SHADER, SHADERS / frag)
        self.id = GL.glCreateProgram()
        GL.glAttachShader(self.id, vs)
        GL.glAttachShader(self.id, fs)
        GL.glLinkProgram(self.id)
        if not GL.glGetProgramiv(self.id, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(self.id)
            log = log.decode(errors="replace") if isinstance(log, bytes) else str(log)
            raise RuntimeError(f"{vert} + {frag} failed to link:\n{log}")
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        self._locations: dict[str, int] = {}

    def use(self) -> None:
        GL.glUseProgram(self.id)

    def set(self, name: str, value) -> None:
        loc = self._locations.get(name)
        if loc is None:
            loc = self._locations[name] = GL.glGetUniformLocation(self.id, name)
        if loc < 0:
            return  # the compiler removed an unused uniform
        if isinstance(value, (bool, int, np.integer)):
            GL.glUniform1i(loc, int(value))
        elif isinstance(value, (float, np.floating)):
            GL.glUniform1f(loc, float(value))
        else:
            v = [float(x) for x in value]
            if len(v) == 2:
                GL.glUniform2f(loc, *v)
            elif len(v) == 3:
                GL.glUniform3f(loc, *v)
            elif len(v) == 4:
                GL.glUniform4f(loc, *v)
            else:
                raise ValueError(f"uniform {name}: unsupported value {value!r}")


class Target:
    """A texture you can render into (texture + framebuffer object).

    mipmaps: the texture is sampled with mipmaps, which the owner rebuilds after drawing
    (build_mipmaps). anisotropy: up to this much anisotropic filtering, if the GPU has it.
    """

    def __init__(self, w: int, h: int, internal=GL.GL_RGBA16F, fmt=GL.GL_RGBA, typ=GL.GL_FLOAT,
                 mipmaps: bool = False, anisotropy: float = 1.0):
        self.w, self.h = w, h
        self.mipmaps = mipmaps
        self.tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal, w, h, 0, fmt, typ, None)
        min_filter = GL.GL_LINEAR_MIPMAP_LINEAR if mipmaps else GL.GL_LINEAR
        for pname, value in ((GL.GL_TEXTURE_MIN_FILTER, min_filter), (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
                             (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, pname, value)
        if anisotropy > 1.0 and has_extension("GL_EXT_texture_filter_anisotropic"):
            limit = float(GL.glGetFloatv(MAX_TEXTURE_MAX_ANISOTROPY))
            GL.glTexParameterf(GL.GL_TEXTURE_2D, TEXTURE_MAX_ANISOTROPY, min(anisotropy, limit))
        if mipmaps:
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)   # allocates the smaller levels
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.tex, 0)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"framebuffer {w}x{h} incomplete: {status:#x}")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def bind(self) -> None:
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.w, self.h)

    def build_mipmaps(self) -> None:
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)

    def read(self, channels: int = 4) -> np.ndarray:
        """The texture's pixels as float32, shape (h, w, channels), row 0 at the bottom."""
        fmt = {3: GL.GL_RGB, 4: GL.GL_RGBA}[channels]
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.fbo)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        data = GL.glReadPixels(0, 0, self.w, self.h, fmt, GL.GL_FLOAT)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
        return np.frombuffer(np.asarray(data, dtype=np.float32).tobytes(), dtype=np.float32).reshape(self.h, self.w, channels)

    def delete(self) -> None:
        GL.glDeleteFramebuffers(1, [self.fbo])
        GL.glDeleteTextures(1, [self.tex])


def upload_texture(rgba: np.ndarray) -> int:
    """RGBA8 texture with mipmaps from an (h, w, 4) uint8 array; row 0 is v = 0."""
    tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    h, w = rgba.shape[:2]
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)
    GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
    for pname, value in ((GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR), (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
                         (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)):
        GL.glTexParameteri(GL.GL_TEXTURE_2D, pname, value)
    return tex


def _query(qid: int, pname: int) -> int:
    # 32-bit read: PyOpenGL's NumPy layer can't fill the 64-bit variant, and a pass
    # would have to take over 4 seconds to overflow 32 bits of nanoseconds.
    out = np.zeros(1, dtype=np.uint32)
    GL.glGetQueryObjectuiv(qid, pname, out)
    return int(out[0])


class GpuTimer:
    """GPU time of one render pass, from OpenGL timer queries (core since OpenGL 3.3)."""

    RING = 4

    def __init__(self):
        self.ids = [int(q) for q in np.atleast_1d(GL.glGenQueries(self.RING))]
        self.issued = [False] * self.RING
        self.slot = 0
        self.samples: list[float] = []

    def __enter__(self):
        if self.issued[self.slot]:      # still waiting for that query's answer: wait now
            self.collect(wait=True)
        GL.glBeginQuery(GL.GL_TIME_ELAPSED, self.ids[self.slot])
        return self

    def __exit__(self, *exc):
        GL.glEndQuery(GL.GL_TIME_ELAPSED)
        self.issued[self.slot] = True
        self.slot = (self.slot + 1) % self.RING
        self.collect(wait=False)
        return False

    def collect(self, wait: bool) -> None:
        for i, qid in enumerate(self.ids):
            if not self.issued[i]:
                continue
            if not wait and not _query(qid, GL.GL_QUERY_RESULT_AVAILABLE):
                continue
            self.samples.append(_query(qid, GL.GL_QUERY_RESULT) / 1e6)
            self.issued[i] = False

    def mean(self, clear: bool = True) -> float:
        value = float(np.mean(self.samples)) if self.samples else 0.0
        if clear:
            self.samples.clear()
        return value


class FullscreenPass:
    """Draws one triangle that covers the screen (fullscreen.vert makes the corners)."""

    def __init__(self):
        self.vao = GL.glGenVertexArrays(1)

    def draw(self) -> None:
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
