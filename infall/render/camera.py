"""The game camera, and turning screen positions into points on the play plane.

The default camera keeps north (-z) at the top of the screen, so twin-stick controls map
straight onto the plane. It follows a point between the ship and the hole, and it tilts
lower and closer as the ship nears the hole, where the lensing is worth seeing. A chase
camera that turns with the ship is there only to compare the two in the grey-box.

Picking: the mouse points at a pixel, and what that pixel shows is wherever the pixel's bent
light ray first crosses the plane. lens.first_plane_hit() follows that ray exactly as the
shader does, so the ship aims at what the player sees under the cursor.

Finding (find_pixel, shadow_edge): pick run backwards, for the how-it-works overlay's markers
(infall/overlay.py). find_pixel searches for the pixel whose bent ray lands on a plane point,
with Newton's method on pick itself; shadow_edge walks out from the hole's centre to where the
rays stop falling in, which is where the shader draws the photon ring.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import glm

from . import lens

NORTH = "north"
CHASE = "chase"
Y = glm.vec3(0.0, 1.0, 0.0)

# Finding a plane point's pixel (find_pixel): Newton's method on pick, in image pixels
SEARCH_SLOPE = 0.5      # px: pick's slopes are worked out between pixels this far apart
SEARCH_STEPS = 16       # Newton steps at most...
SEARCH_DONE = 0.01      # ...and the search stops once a step is shorter than this (px)
SEARCH_HALVINGS = 12    # a step whose pixel lands nowhere, or further off, is halved this many times at most
SEARCH_REACH = 0.5      # no step goes more than this share of the way to the hole's centre, so none
                        # jumps across the shadow to the image on the far side
SEARCH_WALK = 0.01      # of the image's height: the steps out from the straight projection when its
                        # own ray falls in...
SEARCH_WALKS = 200      # ...this many at most (twice the image's height)
SEARCH_LANDS = 0.02     # u: a pixel is the point's only if pick lands this close to it
# The shadow's edge (shadow_edge)
RING_IMPACT = 1.5 * math.sqrt(3.0)  # r_s: rays aimed closer than this to the centre fall in; the shader
                                    # draws the photon ring at exactly this impact parameter
RING_DONE = 0.05        # px: the edge is found to within this
RING_CROSSINGS = 8      # a two-hole ray is followed through this many crossings of the plane at most


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class View:
    """One camera: where it is and where it looks, in world units. fov is vertical, in degrees."""
    pos: glm.vec3
    right: glm.vec3
    up: glm.vec3
    forward: glm.vec3
    fov: float

    @property
    def tan_half_fov(self) -> float:
        return math.tan(math.radians(self.fov) / 2.0)

    def hole_elevation(self) -> float:
        """The camera's angle above the plane, seen from the hole. This, not the tilt toward
        the look-at point, sets how strong the lensing looks."""
        return math.degrees(math.asin(max(-1.0, min(1.0, self.pos.y / max(glm.length(self.pos), 1e-9)))))

    def ground_axes(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Screen right and screen up as directions on the plane, (x, z) unit vectors."""
        def flat(v: glm.vec3) -> tuple[float, float]:
            n = math.hypot(v.x, v.z)
            return (v.x / n, v.z / n) if n > 1e-9 else (0.0, 0.0)
        up = self.up if math.hypot(self.up.x, self.up.z) > 1e-6 else self.forward
        return flat(self.right), flat(up)

    def ray(self, ndc_x: float, ndc_y: float, aspect: float) -> glm.vec3:
        """The camera ray through a point of the image, built exactly as in the shader."""
        t = self.tan_half_fov
        return glm.normalize(self.forward + ndc_x * aspect * t * self.right + ndc_y * t * self.up)

    def project(self, x: float, z: float, aspect: float) -> tuple[float, float] | None:
        """Where a plane point appears if light went straight (no lensing): image NDC, y up."""
        d = glm.vec3(x, 0.0, z) - self.pos
        depth = glm.dot(d, self.forward)
        if depth <= 1e-6:
            return None
        t = self.tan_half_fov
        return glm.dot(d, self.right) / (depth * t * aspect), glm.dot(d, self.up) / (depth * t)


def pixel_to_ndc(px: float, py: float, width: int, height: int) -> tuple[float, float]:
    """Image pixel position (origin top-left, pixel centres at +0.5) to NDC (y up)."""
    return px / width * 2.0 - 1.0, 1.0 - py / height * 2.0


def pick(view: View, ndc_x: float, ndc_y: float, aspect: float, rs: float,
         companion: tuple[float, float, float] | None = None) -> tuple[str, float, float] | None:
    """The plane point (world units) that the image shows at this NDC position.

    Returns (how, x, z): how is "lens" when the bent ray crosses the plane, "straight" when
    it doesn't (it fell into a hole or left for the sky) and a straight ray would, as a
    fallback; None when neither crosses it. companion: the companion hole as the picture shows
    it, (x, z, r_s) in world units, as given to Renderer.render(); None while it is away.
    """
    d = view.ray(ndc_x, ndc_y, aspect)
    if companion is None:
        status, x, z = lens.first_plane_hit(view.pos / rs, d)
    else:
        cx, cz, size = companion
        status, x, z = lens.first_plane_hit_companion(view.pos / rs, d, (cx / rs, 0.0, cz / rs, size / rs))
    if status == "hit":
        return "lens", x * rs, z * rs
    if d.y < -1e-6:
        t = -view.pos.y / d.y
        return "straight", view.pos.x + d.x * t, view.pos.z + d.z * t
    return None


def ndc_to_pixel(ndc_x: float, ndc_y: float, width: int, height: int) -> tuple[float, float]:
    """NDC (y up) to image pixels from the top-left: pixel_to_ndc's inverse."""
    return (ndc_x + 1.0) * 0.5 * width, (1.0 - ndc_y) * 0.5 * height


def find_pixel(view: View, x: float, z: float, width: int, height: int, rs: float,
               companion: tuple[float, float, float] | None = None,
               lands: float = SEARCH_LANDS) -> tuple[float, float] | None:
    """The pixel (image pixels from the top-left) whose bent ray lands on the plane point (x, z)
    (u): pick run backwards. Of the point's images through the lens, the main one, on the
    straight projection's side of the hole. It may lie outside the image. None if no pixel's
    pick lands within `lands` u of the point by the lens (a "lens" landing; the straight
    fallback is no landing): the point is behind the camera, or hidden by the hole.

    Newton's method in the image's pixels, on pick itself, with its slopes worked out between
    pixels SEARCH_SLOPE apart. It starts at the straight projection, View.project's answer,
    which is the right place far from the hole and on the main image's side near it. A step is
    halved until its pixel lands nearer the point (so each step gets closer, and the search
    can't run off), and no step goes more than SEARCH_REACH of the way to the hole's centre (so
    it can't jump the shadow to the far image). Where the straight projection's own ray falls in,
    it first walks out from there, away from the hole's centre, to the first ray that lands:
    the lens moves the main image of a point out from the hole."""
    aspect = width / height

    def miss(px: float, py: float) -> tuple[float, float] | None:
        """Where pick lands from this pixel, less the point (u); None if it doesn't land by the lens."""
        hit = pick(view, *pixel_to_ndc(px, py, width, height), aspect, rs, companion)
        return (hit[1] - x, hit[2] - z) if hit is not None and hit[0] == "lens" else None

    straight = view.project(x, z, aspect)
    if straight is None:
        return None
    sx, sy = ndc_to_pixel(*straight, width, height)
    hole = view.project(0.0, 0.0, aspect)
    cx, cy = ndc_to_pixel(*hole, width, height) if hole is not None else (math.inf, math.inf)
    px, py = sx, sy
    f = miss(px, py)
    if f is None:
        ux, uy = sx - cx, sy - cy
        n = math.hypot(ux, uy) if hole is not None else 0.0
        ux, uy = (ux / n, uy / n) if n > 1e-9 else (0.0, -1.0)
        step = SEARCH_WALK * height
        for k in range(1, SEARCH_WALKS + 1):
            px, py = sx + ux * step * k, sy + uy * step * k
            f = miss(px, py)
            if f is not None:
                break
        else:
            return None
    for _ in range(SEARCH_STEPS):
        slopes = []
        for hx, hy in ((SEARCH_SLOPE, 0.0), (0.0, SEARCH_SLOPE)):
            g = miss(px + hx, py + hy)
            if g is not None:
                slopes.append(((g[0] - f[0]) / SEARCH_SLOPE, (g[1] - f[1]) / SEARCH_SLOPE))
                continue
            g = miss(px - hx, py - hy)           # the far side of the edge of what lands: the near side
            if g is None:
                return None
            slopes.append(((f[0] - g[0]) / SEARCH_SLOPE, (f[1] - g[1]) / SEARCH_SLOPE))
        (ax, az), (bx, bz) = slopes              # d(landing)/d(px), d(landing)/d(py)
        det = ax * bz - bx * az
        if abs(det) < 1e-18:
            break
        dx = (-bz * f[0] + bx * f[1]) / det      # the step that would bring the miss to nothing
        dy = (az * f[0] - ax * f[1]) / det
        size = math.hypot(dx, dy)
        reach = SEARCH_REACH * math.hypot(px - cx, py - cy)
        if size > reach:
            dx, dy, size = dx * reach / size, dy * reach / size, reach
        off = math.hypot(*f)
        t = 1.0
        for _ in range(SEARCH_HALVINGS):
            g = miss(px + t * dx, py + t * dy)
            if g is not None and math.hypot(*g) < off:
                break
            t *= 0.5
        else:
            break                                # no step gets closer: this is as close as it gets
        px, py, f = px + t * dx, py + t * dy, g
        if t * size < SEARCH_DONE:
            break
    if math.hypot(*f) > lands:
        return None
    if hole is not None and (px - cx) * (sx - cx) + (py - cy) * (sy - cy) < 0.0:
        return None                              # an image on the far side of the hole
    return px, py


def falls_in(view: View, ndc_x: float, ndc_y: float, aspect: float, rs: float,
             companion: tuple[float, float, float] | None = None) -> bool:
    """Whether the ray through this point of the image ends in the main hole, as the shader
    draws it black. With one hole the ray's impact parameter is the same all along it, so it
    falls in exactly when that is under RING_IMPACT, the rule the shader draws its ring by. With
    the companion in, lens.follow_companion follows it through each crossing of the plane, as
    the shader does, until it falls into a hole or gets away; a ray that runs out of steps is
    drawn black too."""
    d = view.ray(ndc_x, ndc_y, aspect)
    origin = view.pos / rs
    if companion is None:
        return glm.length(glm.cross(origin, d)) < RING_IMPACT
    cx, cz, size = companion
    hole = (cx / rs, 0.0, cz / rs, size / rs)
    side = 1.0 if origin.y >= 0.0 else -1.0
    for _ in range(RING_CROSSINGS):
        ray = lens.follow_companion(origin, d, hole)
        if ray.status != "hit":
            return ray.status == "unfinished" or ray.by == "main"
        side = -side                             # on through the plane, from just past it
        origin, d = glm.vec3(ray.x, side * 1e-7, ray.z), glm.vec3(*ray.vel)
    return False


def shadow_edge(view: View, width: int, height: int, rs: float, toward: tuple[float, float] = (0.0, -1.0),
                companion: tuple[float, float, float] | None = None) -> tuple[float, float] | None:
    """The pixel where the main hole's shadow ends, going out from the hole's centre along
    toward (image pixels; (0, -1) is straight up the image): the first ray that no longer falls
    in (falls_in), found by halving. The shader draws the photon ring there. None if the hole's
    centre is behind the camera, or its own ray doesn't fall in (the companion has moved the
    shadow off it)."""
    aspect = width / height
    hole = view.project(0.0, 0.0, aspect)
    if hole is None:
        return None
    cx, cy = ndc_to_pixel(*hole, width, height)
    n = math.hypot(*toward)
    ux, uy = toward[0] / n, toward[1] / n

    def dark(t: float) -> bool:
        return falls_in(view, *pixel_to_ndc(cx + ux * t, cy + uy * t, width, height), aspect, rs, companion)

    if not dark(0.0):
        return None
    far = max(glm.length(view.pos) / rs, RING_IMPACT * 1.01)      # the shadow's size seen from here, roughly
    hi = 1.5 * math.asin(RING_IMPACT / far) * height / (2.0 * view.tan_half_fov)
    lo = 0.0
    while dark(hi):
        lo, hi = hi, hi * 1.5
        if hi > 4.0 * height:
            return None
    while hi - lo > RING_DONE:
        mid = 0.5 * (lo + hi)
        if dark(mid):
            lo = mid
        else:
            hi = mid
    return cx + ux * hi, cy + uy * hi


class CameraRig:
    """Follows the ship. Units are world units, except the *_rs distances, which scale with
    the hole as it grows."""

    def __init__(self):
        self.mode = NORTH
        self.fov = 50.0
        self.distance_far = 80.0     # from the look-at point, when the ship is far from the hole
        self.distance_near = 62.0    # ... and when it is close
        self.elev_far = 50.0         # degrees above the plane
        self.elev_near = 30.0        # the floor until 25 degrees has been checked
        self.near_rs = 8.0           # ship this close (x r_s) or closer: fully "near"
        self.far_rs = 30.0           # this far or farther: fully "far"
        self.hole_pull = 0.3         # look-at point = ship moved this share of the way to the hole
        self.lead = 0.3              # seconds of the ship's velocity added to the look-at point
        self.stiffness = 5.0         # per second; how fast the camera catches up
        self.target = glm.vec2(0.0, 30.0)
        self.closeness = 0.0         # 0 far .. 1 near
        self.heading = glm.vec2(0.0, -1.0)   # chase camera only
        self.snap = True

    def update(self, ship_pos, ship_vel, rs: float, dt: float) -> None:
        sx, sz = float(ship_pos[0]), float(ship_pos[1])
        vx, vz = float(ship_vel[0]), float(ship_vel[1])
        want = glm.vec2(sx, sz) * (1.0 - self.hole_pull) + glm.vec2(vx, vz) * self.lead
        r = math.hypot(sx, sz)
        want_close = 1.0 - smoothstep(self.near_rs * rs, self.far_rs * rs, r)
        k = 1.0 if self.snap else 1.0 - math.exp(-self.stiffness * dt)
        self.target += (want - self.target) * k
        self.closeness += (want_close - self.closeness) * k
        speed = math.hypot(vx, vz)
        if speed > 2.0:
            h = glm.vec2(vx, vz) / speed
            self.heading = glm.normalize(self.heading + (h - self.heading) * (1.0 if self.snap else 1.0 - math.exp(-2.0 * dt)) + glm.vec2(1e-9))
        self.snap = False

    @property
    def elevation(self) -> float:
        return self.elev_far + (self.elev_near - self.elev_far) * self.closeness

    @property
    def distance(self) -> float:
        return self.distance_far + (self.distance_near - self.distance_far) * self.closeness

    def view(self) -> View:
        el = math.radians(self.elevation)
        target = glm.vec3(self.target.x, 0.0, self.target.y)
        if self.mode == NORTH:
            back = glm.vec3(0.0, 0.0, 1.0)            # the camera sits south of what it looks at
        else:
            back = -glm.vec3(self.heading.x, 0.0, self.heading.y)
        pos = target + self.distance * (math.sin(el) * Y + math.cos(el) * back)
        forward = glm.normalize(target - pos)
        right = glm.normalize(glm.cross(forward, Y))
        up = glm.cross(right, forward)
        return View(pos, right, up, forward, self.fov)


def blend(a: View, b: View, k: float) -> View:
    """A view between a (k = 0) and b (k = 1): position and direction eased, kept level."""
    k = smoothstep(0.0, 1.0, k)
    pos = a.pos + (b.pos - a.pos) * k
    forward = glm.normalize(a.forward + (b.forward - a.forward) * k)
    right = glm.normalize(glm.cross(forward, Y))
    return View(pos, right, glm.cross(right, forward), forward, a.fov + (b.fov - a.fov) * k)


def orbit_view(target_x: float, target_z: float, distance: float, elevation: float, azimuth: float = 0.0,
               fov: float = 50.0) -> View:
    """A camera looking at a plane point from elevation degrees up, swung azimuth degrees east of
    due south. Azimuth 0 is the north-up view."""
    el, az = math.radians(elevation), math.radians(azimuth)
    target = glm.vec3(target_x, 0.0, target_z)
    back = glm.vec3(math.sin(az), 0.0, math.cos(az))
    pos = target + distance * (math.sin(el) * Y + math.cos(el) * back)
    forward = glm.normalize(target - pos)
    right = glm.normalize(glm.cross(forward, Y))
    return View(pos, right, glm.cross(right, forward), forward, fov)


def fixed_view(target_x: float, target_z: float, distance: float, elevation: float, fov: float = 50.0) -> View:
    """A north-up camera that doesn't move, for tests and screenshots."""
    rig = CameraRig()
    rig.target = glm.vec2(target_x, target_z)
    rig.closeness = 0.0
    rig.elev_far, rig.distance_far, rig.fov = elevation, distance, fov
    return rig.view()
