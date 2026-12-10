"""The frame: the play plane, the black hole seen through its own lensing, bloom, tone mapping.

Passes, in order (once, at start-up: the smooth sky is baked into a cube map, sky.py):
1. plane      sprites drawn from above into the plane texture (plane.py)
2. black hole every pixel's light ray is bent by the hole (shaders/blackhole.frag); where it
              crosses the plane it picks up the disk and the plane texture
   (inset     on the title, the hangar's ship drawn straight into a box on the HDR frame, plane.Inset)
3. bloom      a 6-level blur of the whole image, down then up, the wider levels counting for more;
              on the way, anamorphic streaks from the lights above a threshold (streak.frag)
4. composite  the camera's finish: bloom mixed in, streaks added, vignette, ACES tone mapping,
              gamma, a colour grade, film grain and dither, into an 8-bit image
5. HUD        text and marks over the finished image, at full size (hud.py)

The shader works in units of r_s. The game's world units are divided by the hole's current
r_s here, so a growing hole looks bigger, and its disk with it.
"""
from __future__ import annotations

import glfw
import numpy as np
from OpenGL import GL
from PIL import Image

from . import lens
from .camera import View
from .gl import FullscreenPass, GpuTimer, Program, Target
from .hud import HudLayer
from .moments import quiet as moments_quiet
from .plane import Inset, PlaneLayer
from .sky import Sky
from .sky import texel_angle as sky_texel_angle

LOOK = dict(
    disk_heat=1.0,           # how hot the disk looks: at 1 its hottest gas is white-gold
    disk_brightness=2.2,
    spin_speed=4.0,
    doppler=1.0,             # 0 = no Doppler/gravity shift, 1 = full
    colour_shift=0.6,        # how much of the shift reaches the disk's colour
    beaming=3.0,             # gas coming toward us is brighter by the shift to this power
    ring_glow=4.0,           # the photon ring
    inflow_glow=0.1,         # the faint gas spiralling in across the play area

    star_brightness=1.0,
    star_size=0.00035,       # radians
    sky_brightness=0.5,      # the baked sky (sky.py)
    bloom_strength=0.05,
    bloom_radius=0.005,
    bloom_spread=1.3,        # above 1, each wider level of the bloom counts for more: a wider, softer glow
    streak_strength=0.25,    # the anamorphic streaks through the brightest lights (0 switches them off)
    streak_threshold=2.0,    # linear brightness a light must pass to streak: kills and the title, not the disk
    streak_attenuation=0.98,    # per quarter-size texel of a 1920-wide frame: nearer 1 is longer
    streak_tint=(0.55, 0.75, 1.25),
    vignette=0.3,            # how much darker the corners are
    grade=1.0,               # the filmic colour grade, 0..1 (composite.frag)
    grain=0.02,              # film grain, in display units (1/255 is one 8-bit step)
    exposure=1.0,
    plane_gain=1.5,          # brightness of everything on the play plane
)
BLOOM_LEVELS = 6
STREAK_STEPS = (1.0, 4.0, 16.0, 64.0)   # texels between taps in each streak pass, on a 1920-wide frame
STREAK_REFERENCE = 480                  # the quarter-size image's width on a 1920-wide frame


def letterbox(fb_w: int, fb_h: int, width: int, height: int) -> tuple[int, int, int, int]:
    """Where a width x height image goes in a framebuffer, keeping its shape: x, y (from the
    bottom-left), w, h. All zero while the framebuffer has no size (a minimised window)."""
    scale = min(fb_w / width, fb_h / height)
    w, h = int(width * scale), int(height * scale)
    return (fb_w - w) // 2, (fb_h - h) // 2, w, h


def cursor_to_image(cx: float, cy: float, window_size: tuple[int, int], framebuffer_size: tuple[int, int],
                    image_size: tuple[int, int]) -> tuple[float, float] | None:
    """A cursor position (window coordinates from the top-left) to image pixels (from the top-left),
    or None while the window has no size: Windows reports 0 x 0 for a minimised window."""
    (ww, wh), (fw, fh), (iw, ih) = window_size, framebuffer_size, image_size
    if min(ww, wh, fw, fh) <= 0:
        return None
    x, y, w, h = letterbox(fw, fh, iw, ih)
    if w <= 0 or h <= 0:
        return None
    fx, fy = cx * fw / ww, cy * fh / wh          # window units to framebuffer pixels (they differ on HiDPI)
    top = fh - (y + h)                           # the image's top edge, counted from the top
    return (fx - x) * iw / w, (fy - top) * ih / h


class Renderer:
    def __init__(self, width: int, height: int, plane_size: int = 4096, plane_half: float = 64.0,
                 anisotropy: float = 8.0):
        self.width, self.height = width, height
        self.fullscreen = FullscreenPass()
        self.bh = Program("fullscreen.vert", "blackhole.frag")
        self.down = Program("fullscreen.vert", "bloom_down.frag")
        self.up = Program("fullscreen.vert", "bloom_up.frag")
        self.comp = Program("fullscreen.vert", "composite.frag")
        self.streak_pass = Program("fullscreen.vert", "streak.frag")
        self.hdr_full = Target(width, height)
        self.hdr_half = Target(width // 2, height // 2)
        self.bloom: list[Target] = []
        w, h = width // 2, height // 2
        for _ in range(BLOOM_LEVELS):
            self.bloom.append(Target(max(w, 1), max(h, 1)))
            w, h = w // 2, h // 2
        quarter = self.bloom[1]                 # the streaks are drawn at the bloom's quarter size
        self.streaks = [Target(quarter.w, quarter.h), Target(quarter.w, quarter.h)]
        for t in self.streaks:                  # black until drawn: the composite reads them even when off
            t.bind()
            GL.glClearColor(0.0, 0.0, 0.0, 0.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        self.streak = self.streaks[0]           # the last streak pass's result
        self.frames = 0                         # frames drawn, for the film grain
        self.ldr = Target(width, height, GL.GL_RGBA8, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
        self.plane = PlaneLayer(plane_size, plane_half, anisotropy)
        self.sky = Sky()
        self.hud = HudLayer()
        self.timers = {name: GpuTimer() for name in ("plane", "black hole", "bloom", "composite", "hud")}
        self.look = dict(LOOK)
        self.half_res = False
        self.bloom_on = True
        self.debug = 0          # 1: which image of the disk each pixel sees; 2: first plane crossing

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def render(self, view: View, rs: float, t: float, instances: np.ndarray, target: Target | None = None,
               hud: np.ndarray | None = None, moments: dict | None = None, inset: Inset | None = None,
               companion: tuple[float, float, float] | None = None) -> None:
        """Draw one frame into self.ldr, with the HUD rows (hud.py) on top. With target given,
        only the black-hole pass runs, into it. moments: the black-hole shader's uniforms for
        brief happenings (moments.Moments.uniforms()); None draws none. inset: sprites drawn
        straight into a box on the frame before the bloom (plane.Inset). companion: the companion
        hole as this frame shows it, (x, z, r_s) in world units (scene.companion_at()), or None
        while it is away; camera.pick() must be given the same to aim at what is drawn."""
        with self.timers["plane"]:
            self.plane.draw(instances)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_BLEND)
        hdr = target or (self.hdr_half if self.half_res else self.hdr_full)
        with self.timers["black hole"]:
            self._black_hole(view, rs, t, hdr, moments_quiet() if moments is None else moments, companion)
        if target is not None:
            return
        if inset is not None and len(inset.rows):
            self._inset(hdr, inset)
        bloom_on = self.bloom_on and self.debug == 0
        look = self.look
        streaks_on = bloom_on and look["streak_strength"] > 0.0
        with self.timers["bloom"]:
            if bloom_on:
                self._bloom(hdr, streaks_on)
        self.frames += 1
        finish = 1.0 if self.debug == 0 else 0.0     # the debug views show their numbers plain
        with self.timers["composite"]:
            self.ldr.bind()
            c = self.comp
            c.use()
            for unit, tex in enumerate((hdr.tex, self.bloom[0].tex, self.streak.tex)):
                GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            c.set("uScene", 0)
            c.set("uBloom", 1)
            c.set("uStreak", 2)
            c.set("uBloomStrength", look["bloom_strength"] if bloom_on else 0.0)
            c.set("uStreakStrength", look["streak_strength"] if streaks_on else 0.0)
            c.set("uStreakTint", tuple(look["streak_tint"]))
            c.set("uVignette", look["vignette"] * finish)
            c.set("uAspect", self.aspect)
            c.set("uExposure", look["exposure"])
            c.set("uGrade", look["grade"] * finish)
            c.set("uGrain", look["grain"] * finish)
            c.set("uFrame", float(self.frames % 100000))
            self.fullscreen.draw()
        if hud is not None and len(hud):
            with self.timers["hud"]:
                self.ldr.bind()
                self.hud.draw(hud, self.width, self.height)

    def _black_hole(self, view: View, rs: float, t: float, target: Target, moments: dict,
                    companion: tuple[float, float, float] | None = None) -> None:
        look = self.look
        target.bind()
        p = self.bh
        p.use()
        p.set("uResolution", (target.w, target.h))
        p.set("uCamPos", view.pos / rs)
        if companion is None:                   # set every frame: the program keeps the last values
            p.set("uCompanion", (0.0, 0.0, 0.0, 0.0))
            p.set("uCompanionFrac", 0.0)
        else:
            cx, cz, size = companion
            p.set("uCompanion", (cx / rs, 0.0, cz / rs, size / rs))
            p.set("uCompanionFrac", lens.companion_step_frac(size / rs))
        p.set("uCamRight", view.right)
        p.set("uCamUp", view.up)
        p.set("uCamForward", view.forward)
        p.set("uTanHalfFov", view.tan_half_fov)
        p.set("uTime", float(t))
        p.set("uMaxSteps", lens.MAX_STEPS)
        p.set("uStepScale", lens.STEP_SCALE)
        p.set("uMinStep", lens.MIN_STEP)
        p.set("uMaxStepFrac", lens.MAX_STEP_FRAC)
        p.set("uBoundRadius", lens.BOUND_RADIUS)
        p.set("uDiskInner", lens.DISK_INNER)
        p.set("uDiskOuter", lens.DISK_OUTER)
        p.set("uTempPeak", lens.T_PEAK)
        p.set("uDiskHeat", look["disk_heat"])
        p.set("uDiskBrightness", look["disk_brightness"])
        p.set("uSpinSpeed", look["spin_speed"])
        p.set("uDoppler", look["doppler"])
        p.set("uColourShift", look["colour_shift"])
        p.set("uBeaming", look["beaming"])
        p.set("uRingGlow", look["ring_glow"])
        p.set("uInflowGlow", look["inflow_glow"])
        for name, value in moments.items():
            p.set(name, value)
        p.set("uStarBrightness", look["star_brightness"])
        p.set("uStarSize", look["star_size"])
        p.set("uSkyBrightness", look["sky_brightness"])
        p.set("uSkyTexelAngle", sky_texel_angle(self.sky.size))
        p.set("uDebug", int(self.debug))
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.sky.tex)
        p.set("uSky", 1)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.plane.target.tex)
        p.set("uPlane", 0)
        p.set("uPlaneOn", 1)
        p.set("uPlaneHalf", self.plane.half / rs)
        p.set("uPlaneGain", look["plane_gain"])
        self.fullscreen.draw()

    def _inset(self, hdr: Target, inset: Inset) -> None:
        """The inset's sprites into its box on the HDR frame (half size in half-res mode). They get
        the plane's gain, as the black-hole shader gives the plane, so a ship looks as bright as
        it does in play."""
        sx, sy = hdr.w / self.width, hdr.h / self.height
        left, top, size = inset.box
        x, w = round(left * sx), max(1, round(size * sx))
        y, h = round((self.height - top - size) * sy), max(1, round(size * sy))   # GL counts from the bottom
        rows = np.array(inset.rows, dtype=np.float32)
        rows[:, 6:9] *= self.look["plane_gain"]
        hdr.bind()
        GL.glViewport(x, y, w, h)
        self.plane.draw_sprites(rows, inset.half)
        GL.glViewport(0, 0, hdr.w, hdr.h)

    def _bloom(self, source: Target, streaks: bool = False) -> None:
        d = self.down
        d.use()
        d.set("uSource", 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        src = source
        for level, dst in enumerate(self.bloom):
            dst.bind()
            GL.glBindTexture(GL.GL_TEXTURE_2D, src.tex)
            d.set("uSourceSize", (src.w, src.h))
            d.set("uFirstLevel", level == 0)
            self.fullscreen.draw()
            src = dst
        if streaks:                             # from the quarter-size level, before the way up adds onto it
            self._streaks(self.bloom[1])
        u = self.up
        u.use()
        u.set("uSource", 0)
        u.set("uRadius", self.look["bloom_radius"])
        u.set("uSpread", self.look["bloom_spread"])
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
        GL.glBlendEquation(GL.GL_FUNC_ADD)
        for level in range(len(self.bloom) - 1, 0, -1):
            self.bloom[level - 1].bind()
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.bloom[level].tex)
            self.fullscreen.draw()
        GL.glDisable(GL.GL_BLEND)

    def _streaks(self, source: Target) -> None:
        """Kawase's streak passes (shaders/streak.frag), ping-ponging between two quarter-size
        targets; self.streak ends up holding the result. The steps and the fall-off are scaled
        with the image, so a streak is the same share of the frame at any size."""
        scale = source.w / STREAK_REFERENCE
        s = self.streak_pass
        s.use()
        s.set("uSource", 0)
        s.set("uTexel", 1.0 / source.w)
        s.set("uAttenuation", self.look["streak_attenuation"] ** (1.0 / scale))
        s.set("uThreshold", self.look["streak_threshold"])
        src = source
        for i, step in enumerate(STREAK_STEPS):
            dst = self.streaks[i % 2]
            dst.bind()
            GL.glBindTexture(GL.GL_TEXTURE_2D, src.tex)
            s.set("uStep", step * scale)
            s.set("uFirst", i == 0)
            self.fullscreen.draw()
            src = dst
        self.streak = src

    def letterbox(self, fb_w: int, fb_h: int) -> tuple[int, int, int, int]:
        """Where present() puts the image in a framebuffer: x, y (from the bottom-left), w, h."""
        return letterbox(fb_w, fb_h, self.width, self.height)

    def window_to_image(self, window, cx: float, cy: float) -> tuple[float, float] | None:
        """A cursor position to image pixels (from the top-left), or None while the window is minimised."""
        return cursor_to_image(cx, cy, glfw.get_window_size(window), glfw.get_framebuffer_size(window),
                               (self.width, self.height))

    def present(self, window) -> None:
        """Scale the finished image into the window, keeping its shape."""
        fw, fh = glfw.get_framebuffer_size(window)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, 0)
        GL.glViewport(0, 0, fw, fh)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        x, y, w, h = self.letterbox(fw, fh)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.ldr.fbo)
        GL.glBlitFramebuffer(0, 0, self.width, self.height, x, y, x + w, y + h, GL.GL_COLOR_BUFFER_BIT, GL.GL_LINEAR)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)

    def screenshot(self) -> Image.Image:
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.ldr.fbo)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        data = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
        if isinstance(data, np.ndarray):
            data = data.tobytes()
        return Image.frombytes("RGB", (self.width, self.height), data).transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    def gpu_ms(self) -> dict[str, float]:
        return {name: timer.mean() for name, timer in self.timers.items()}
