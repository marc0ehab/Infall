"""The how-it-works overlay: pages on the techniques behind the picture, over the paused game.

I or Tab (the gamepad's Back) opens it in play or on the pause screen; Game (app.py) owns its
keys and its state. This module holds what it shows, as data and as HUD rows:
- PAGES: one page for each section of the README's "How it works", or one for two sections
  that explain one idea (docs/plans/phase-4.md has the table). Each names the sections it
  covers by their exact headings, and tests/test_overlay.py reads the README to check them;
- the page it opens at (opening_page): what is on screen first, the sector's hazard, its boss
  or the weapon taken;
- show me (show_next): a page's grey-box switches, stepped through one press at a time;
- markers: what each page pins on the frame (targets), and the pixels where the lens shows
  it (find_marks). A thing on the plane is found by camera.find_pixel, pick run backwards;
  the shadow and the photon ring by camera.shadow_edge; the score and the weapon's meter
  beside where the HUD lays them out. A thing off the frame, or under the panel, gets no marker;
- the panel and the markers as HUD rows (rows), drawn after the tone map like all the HUD.

It only reads the game: nothing here changes the world, the effects or the camera.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from . import screens
from .render import camera, font, hud, lens, scene, tides
from .render import beam as beam_look
from .render.blackhole import LOOK
from .render.camera import View
from .render.moments import FLARES, flare_life
from .sim import beam as sim_beam
from .sim import debris
from .sim.kinds import GIANT, ORBITER, SHADE
from .sim.world import World

# --- The panel, at the left edge between the score and the ships, in pixels of a 1080-pixel-tall image
PANEL_LEFT = screens.MARGIN     # its left edge, the HUD's own margin
PANEL_TOP = 178                 # its top: below the score's multiplier line and chain bar
PANEL_WIDTH = 600               # so the frame's middle stays clear
PANEL_PAD = 24                  # from its edge to the text
TITLE_SIZE = 13                 # "HOW IT WORKS", and the page's number out of all of them
NAME_SIZE = 26                  # the page's name: the longest, THE INNERMOST STABLE ORBIT, fits at this
NAME_GAP = 16                   # from the title line's foot to the name's top
LINE_SIZE = 17                  # the page's lines...
LINE_STEP = 28                  # ...this far apart, top to top
LINES_GAP = 22                  # from the name's foot to the first line's top
MOST_LINES = 5                  # a page has three to five lines; the panel has room for five
KEYS_SIZE = 14                  # the show-me line and the keys line
KEYS_GAP = 18                   # above each of those two lines
LINE_COLOUR = (0.86, 0.91, 0.98)    # the page's lines: a touch under the name's white
# --- Markers: a thin line from the panel to a small ring round the pixel
MARK_RING = 15                  # the ring's radius
MARK_SIZE = 13                  # its strokes are drawn like text of this size...
MARK_WEIGHT = 1.4               # ...this much heavier, so they read on the disk and on the sky
MARK_SIDES = 32                 # the ring's segments
MARK_COLOUR = screens.GOLD
MARK_BESIDE = 6                 # a HUD thing's ring sits this far right of it: over its bright strokes it would
                                # not show (the HUD's light is drawn with MAX blending)
MARK_TRIES = 3                  # a pin with several places (a ring's points, a path's) searches at most this
                                # many of those whose straight projection is in the frame, best first
MARK_INNER = 1.6                # r_s: places nearer the hole are not searched for. Nothing of the game is drawn
                                # inside the swallow radius (1.5 r_s), and there the picture is squeezed against
                                # the shadow's edge; from here out the search found every place it was given
# --- What the pins look for
DISK_BRIGHT = 49.0 / 36.0 * lens.DISK_INNER     # r_s: the disk is hottest here (lens.T_PEAK's radius)
FLARE_SHOWN = 0.15              # a flare is pinned while its light (strength times flare_life) is above this
RIPPLE_SHOWN = 0.05             # the ripple's crest is pinned while its strength is above this...
RIPPLE_REACH = 60.0             # ...and only where it is inside this (u): the arena, well inside the plane's picture
SHOCK_SHOWN = 0.5               # u: a shock wave's front is pinned once it is this far out from the burst...
SHOCK_INNER = 3.0               # r_s: ...where it is at least this far from the hole: nearer, its picture is
                                # squeezed against the shadow's edge, and the disk's glare hides the push
STRETCH_SHOWN = 0.1             # a body is pinned as stretched once it is drawn this much longer (tides.columns)
LANE_AT = 0.25                  # of the way along the beam's safe lane, from its start behind the hole: nearer
                                # the hole than the Shade, which hides further out (on its 24 u ring)
EXHAUST_AGE = 0.2               # s: the exhaust's marker sits on the trail where it was laid this long ago
ROUND_POINTS = 72               # points tried round a circle (the arena's edge, the ripple, the shock wave)
UP, DOWN = (0.0, -1.0), (0.0, 1.0)  # up and down the frame, from the hole's centre to the shadow's edges

SWITCH_NAMES = {"grid": "GRID", "rings": "GUIDE RINGS", "bloom": "BLOOM", "debug": "DEBUG COLOURS",
                "half_res": "HALF-RES HOLE"}


class Switches(NamedTuple):
    """The grey-box switches a show me may use: Game.show_grid (G), Game.show_rings (R), and the
    Renderer's bloom_on (B), debug (C) and half_res (H)."""
    grid: bool
    rings: bool
    bloom: bool
    debug: int
    half_res: bool


@dataclass(frozen=True)
class Page:
    key: str                        # its id, for the opening order and the tools
    name: str                       # its name, in capitals: the stroke font has no others
    lines: tuple[str, ...]          # three to five short lines, written from the README
    sections: tuple[str, ...]       # the README's "How it works" sections it covers, by their exact headings
    pins: tuple[str, ...] = ()      # what it marks on the frame, where that is there (PIN_TARGETS)
    show: tuple[str, ...] = ()      # its show me: the switches a press steps through (Switches' names)


PAGES = (
    Page("bent_light", "BENT LIGHT",
         ("EVERY PIXEL'S RAY IS TRACED BACK FROM",
          "THE CAMERA, BENT BY THE HOLE'S PULL,",
          "IN SMALL STEPS NEAR IT. A RAY THAT",
          "FALLS IN STAYS BLACK: THE SHADOW. THE",
          "PHOTON RING IS LIGHT THAT CIRCLED IT."),
         ("The black hole",), pins=("ring", "shadow"), show=("grid", "half_res")),
    Page("disk", "THE DISK AND ITS FLARES",
         ("A RAY PICKS UP THE GAS'S LIGHT WHERE",
          "IT CROSSES THE DISK. GAS COMING TOWARD",
          "YOU IS BLUER AND FAR BRIGHTER. WHAT",
          "FALLS IN LIGHTS A FLARE AT THE INNER",
          "EDGE, AND THE ORBIT SHEARS IT TO AN ARC."),
         ("The black hole",), pins=("bright_side", "flare")),
    Page("sky", "THE DEEP SKY",
         ("THE GALAXY, ITS DUST AND ITS CLOUDS",
          "ARE PAINTED WITH NOISE ONCE, AT START-",
          "UP, INTO A CUBE MAP: ONE LOOKUP A RAY.",
          "THE STARS ARE WORKED OUT PER PIXEL, SO",
          "THEY STAY SHARP WHERE THE LENS ZOOMS."),
         ("The deep sky",)),
    Page("finish", "THE CAMERA'S FINISH",
         ("THE FRAME IS DRAWN IN HDR, WHERE LIGHT",
          "CAN BE BRIGHTER THAN WHITE. BLOOM: IT",
          "IS HALVED SIX TIMES AND BUILT BACK UP.",
          "THEN STREAKS, A VIGNETTE, ACES TONE",
          "MAPPING, A GRADE AND FILM GRAIN."),
         ("The camera's finish",), show=("bloom",)),
    Page("lens", "SEEN THROUGH THE LENS",
         ("THE GAME IS DRAWN FROM ABOVE INTO ONE",
          "PLANE TEXTURE. A RAY LOOKS IT UP WHERE",
          "IT CROSSES THE PLANE, SO SHIPS BEND",
          "LIKE THE DISK, AND THE MOUSE AIMS DOWN",
          "THE SAME BENT RAY."),
         ("Game objects seen through the lens",), pins=("ship",), show=("debug",)),
    Page("shapes", "SHAPES FROM DISTANCES",
         ("EACH SPRITE WORKS OUT ITS DISTANCE TO",
          "A SHAPE'S EDGE: THERE ARE NO IMAGES.",
          "EDGES SMOOTH OVER ONE PIXEL, AND THE",
          "DISTANCE OUTSIDE GIVES THE GLOW. A",
          "SHIP IS A LIST OF SUCH PARTS."),
         ("Signed-distance sprites", "Ship styles"), pins=("ship",)),
    Page("text", "TEXT",
         ("NO FONT FILE: EACH LETTER IS A FEW",
          "STRAIGHT STROKES, DRAWN AS CAPSULES.",
          "THE HUD GOES ON AFTER THE FINISH: A",
          "DARK BACKING FIRST (MIN BLENDING),",
          "THEN THE LIGHT (MAX), SO NO BEADS."),
         ("Text and the HUD",), pins=("score",)),
    Page("trails", "SPARKS AND TRAILS",
         ("SPARKS LIVE IN FIXED ARRAYS AND FALL",
          "UNDER THE HOLE'S GRAVITY. THE ENGINE",
          "TRAIL IS A RIBBON OF FLAT-ENDED PIECES",
          "THAT FADE INTO EACH OTHER: NO BEADS.",
          "THE EFFECTS ONLY READ THE WORLD."),
         ("Particles", "Trails and kill effects"), pins=("exhaust",)),
    Page("area", "THE PLAYING AREA",
         ("TWO ARMS OF GAS SPIRAL IN, EACH A",
          "LOGARITHMIC SPIRAL. 140 SPECKS OF DUST",
          "RIDE EXACT CIRCULAR ORBITS. THE",
          "ARENA'S EDGE, 60 U OUT, LIGHTS UP",
          "WHERE THE SHIP PRESSES PAST IT."),
         ("The playing area",), pins=("edge",)),
    Page("ripple", "THE RIPPLE",
         ("WHEN THE HOLE GROWS, A RING OF",
          "GRAVITATIONAL WAVES SPREADS AT 30 U A",
          "SECOND. THE SHADER MOVES WHERE EACH",
          "RAY LOOKS UP THE PLANE: OUT AHEAD OF",
          "THE CREST, AND BACK BEHIND IT."),
         ("The ripple",), pins=("ripple",)),
    Page("shock", "THE SHOCK WAVE",
         ("THE PULSE'S BURST PUSHES THE PLANE'S",
          "PICTURE OUT ROUND ITS FRONT, 1 U AT",
          "MOST, IN THE BLACK-HOLE PASS ITSELF:",
          "SO THE HOLE'S LENS BENDS THE WAVE",
          "AS IT BENDS EVERYTHING ELSE."),
         ("The shock wave",), pins=("shock",)),
    Page("sound", "SOUND FROM NUMBERS",
         ("NO SOUND FILES: EVERY CUE IS BUILT",
          "WITH NUMPY AT START-UP, ITS NOTES IN",
          "D MINOR PENTATONIC. THE MUSIC, ORGAN",
          "AND CHOIR FROM WAVETABLES, IS AN 80 S",
          "LOOP, BUILT ONCE AND KEPT."),
         ("Sound from numbers", "The music")),
    Page("gravity", "GRAVITY",
         ("PACZYNSKI-WIITA GRAVITY: NEWTON'S FAR",
          "OUT, BUT NO ORBIT IS STABLE INSIDE",
          "3 R_S. 120 STEPS A SECOND, VELOCITY",
          "VERLET. A PUSH STRAIGHT AT THE HOLE",
          "CAN'T CHANGE YOUR ANGULAR MOMENTUM."),
         ("Gravity",), show=("rings",)),
    Page("tides", "TIDES",
         ("A BODY'S NEAR SIDE IS PULLED HARDER",
          "THAN ITS FAR SIDE: STRETCHED ALONG THE",
          "LINE TO THE HOLE, SQUEEZED ACROSS IT.",
          "EVERY BODY IS DRAWN SO, AS A LOOK;",
          "THE GIANT'S PLATES TEAR OFF FOR REAL."),
         ("Tides on every body", "The Giant and the tides"), pins=("stretched", "giant")),
    Page("difficulty", "DIFFICULTY",
         ("FOUR LEVELS, ONE TABLE OF FACTORS. A",
          "WAVE IS A THREAT BUDGET: A DRONE COSTS",
          "1, A BRUTE 8. EACH SECTOR STEPS THE",
          "BUDGET BACK, SO ITS NEW HAZARD IS",
          "LEARNT UNDER LESS FIRE."),
         ("Difficulty levels", "The difficulty curve and endless")),
    Page("sectors", "SECTORS",
         ("FOUR SECTORS OF FIVE WAVES: THE QUIET",
          "HOLE, THE DEBRIS BELT, THE PULSAR AND",
          "THE COMPANION. ALL OF IT IS WORKED",
          "OUT FROM THE WAVE'S NUMBER, SO A RUN",
          "REPEATS STEP FOR STEP."),
         ("Sectors",)),
    Page("belt", "THE DEBRIS BELT",
         ("TWELVE ROCKS SHARE ONE ORBIT, 34 U",
          "OUT. AS THE HOLE GROWS, REAL DEBRIS",
          "WOULD SPIRAL IN, SO A GENTLE PUSH, A",
          "GAME RULE, HERDS EACH ROCK BACK TO",
          "ITS OWN HOME RADIUS."),
         ("The debris belt",), pins=("belt",)),
    Page("orbit", "THE INNERMOST STABLE ORBIT",
         ("INSIDE 3 R_S NO CIRCULAR ORBIT IS",
          "STABLE: A NUDGE GROWS AND IT FALLS.",
          "EACH HIT KNOCKS THE ORBITER'S RING",
          "LOWER. BELOW THE GOLD LINE ITS ENGINES",
          "GIVE OUT, AND THE HOLE TAKES IT."),
         ("The Orbiter and the innermost stable orbit",), pins=("orbiter",)),
    Page("beam", "THE PULSAR'S BEAM",
         ("A BAND OF LIGHT FROM BEYOND THE WALL,",
          "EACH RAY BENT BY THE SHADER'S OWN",
          "RULE. IT BURNS WHERE THE BENDING",
          "BUNCHES ITS LIGHT, AND A LANE BEHIND",
          "THE HOLE STAYS DARK."),
         ("The pulsar's beam",), pins=("beam",)),
    Page("shadow", "THE HOLE'S SHADOW",
         ("LIGHT AIMED WITHIN 2.6 R_S OF THE",
          "CENTRE FALLS IN, SO NO SWEEP REACHES",
          "THE LANE BEHIND THE HOLE. THE SHADE",
          "HIDES THERE: PUSH IT OUT INTO THE",
          "BEAM, THEN SHOOT."),
         ("The Shade and the hole's shadow",), pins=("shade", "lane")),
    Page("two_holes", "TWO HOLES",
         ("A SMALLER HOLE CIRCLES THE FIRST.",
          "BODIES FEEL BOTH PULLS, AND EACH RAY",
          "BOTH BENDS: ITS ANGULAR MOMENTUM",
          "ABOUT EACH HOLE IS WORKED OUT AGAIN",
          "AFTER EVERY STEP."),
         ("The companion",), pins=("companion",)),
    Page("upgrades", "UPGRADES",
         ("BETWEEN SECTORS, PICK ONE OF THREE.",
          "IT IS A FACTOR THE WORLD HOLDS, NOT A",
          "CHANGE TO THE TUNING, AND THE PICK",
          "REACHES THE WORLD AS AN ACTION, SO A",
          "RUN STILL REPEATS."),
         ("Upgrades",)),
    Page("weapons", "THE SECOND WEAPONS",
         ("THE PULSE SHOVES EVERY ENEMY WITHIN",
          "9 U AWAY. THE LANCE'S PATH IS LIGHT'S",
          "PATH PAST THE HOLE, TRACED EACH STEP",
          "BY THE SHADER'S RULE: AIMED JUST PAST",
          "THE SHADOW, IT WRAPS ROUND."),
         ("The second weapons",), pins=("lance", "meter")),
    Page("overlay", "MARKERS THROUGH THE LENS",
         ("THESE PAGES ONLY READ THE GAME. A",
          "MARKER IS THE PIXEL WHOSE BENT RAY",
          "LANDS ON ITS THING, FOUND BY SEARCHING",
          "FROM THE STRAIGHT PROJECTION, WHICH IS",
          "WRONG NEAR THE HOLE."),
         ("The how-it-works overlay",)),
)
KEYS = tuple(p.key for p in PAGES)


def page_index(key: str) -> int:
    return KEYS.index(key)


# ------------------------------------------------------------------ show me
def flip(name: str, value):
    """A switch the other way: the debug colours as C turns them (0 to 1, anything else to 0)."""
    if name == "debug":
        return 0 if value else 1
    return not value


def show_step(page: Page, now: Switches, opened: Switches) -> int:
    """Which step of the page's show me is on: 0 for none (its switches as they were when the
    overlay opened), k for its k-th switch changed. Read off the switches themselves, so it
    follows the grey-box keys too; with two changed, the later one counts."""
    step = 0
    for k, name in enumerate(page.show, 1):
        if getattr(now, name) != getattr(opened, name):
            step = k
    return step


def show_next(page: Page, now: Switches, opened: Switches) -> Switches:
    """The switches after a press of show me: the page's own put back as they opened, then its
    next one changed; after its last, none. Switches of other pages are left as they are."""
    step = show_step(page, now, opened)
    out = now._replace(**{name: getattr(opened, name) for name in page.show})
    if step < len(page.show):
        name = page.show[step]
        out = out._replace(**{name: flip(name, getattr(opened, name))})
    return out


# ------------------------------------------------------------------ what is on the frame
@dataclass
class Frame:
    """What the overlay reads of the frozen frame, as the frame draws it."""
    world: World
    alpha: float                    # the blend between the world's last two steps
    uniforms: dict                  # the black-hole shader's happenings (Moments.uniforms at the picture's clock)
    view: View
    width: int
    height: int
    companion: tuple[float, float, float] | None = None    # the companion as drawn (scene.companion_at)
    fx: object | None = None        # render.fx.Fx, for the engine trail; None: no trail
    engines: tuple = ((0.0, 0.0),)  # the ship style's engine nozzles (ShipStyle.engines)
    score: int = 0                  # the score the HUD shows
    spin: float = LOOK["spin_speed"]    # the disk's spin, as the shader turns it (uSpinSpeed)


@dataclass(frozen=True)
class Target:
    """A thing to mark. kind "plane": a thing on the plane, at the first of points (x, z) (u) that
    is found, best first; "companion": the companion hole at points[0]; "ring" and "shadow": the
    photon ring and the shadow, found from the hole; "hud": points[0] is its pixel."""
    kind: str
    points: tuple = ()


def in_frame(px: float, py: float, width: int, height: int) -> bool:
    return 0.0 <= px <= width and 0.0 <= py <= height


def shown(px: float, py: float, width: int, height: int) -> bool:
    """A marker at this pixel is drawn: it is on the frame, and its ring is clear of the panel."""
    if not in_frame(px, py, width, height):
        return False
    left, top, right, bottom = panel_box(width, height)
    r = MARK_RING * height / 1080.0
    return not (left - r <= px <= right + r and top - r <= py <= bottom + r)


def _straight_shown(frame: Frame, x: float, z: float) -> bool:
    p = frame.view.project(x, z, frame.width / frame.height)
    return p is not None and shown(*camera.ndc_to_pixel(*p, frame.width, frame.height), frame.width, frame.height)


def _look_at(view: View) -> tuple[float, float]:
    """The plane point at the frame's middle, as straight light sees it."""
    f = view.forward
    t = -view.pos.y / f.y if f.y < -1e-9 else 0.0
    return float(view.pos.x + f.x * t), float(view.pos.z + f.z * t)


def _ship_at(frame: Frame) -> tuple[float, float] | None:
    w = frame.world
    if not w.player_alive:
        return None
    pos, _ = scene.blended(w.ship, np.array([0]), frame.alpha)
    return float(pos[0, 0]), float(pos[0, 1])


def _nearest(points, prefer, count: int | None = None) -> tuple:
    """points (an (n, 2) array), nearest to prefer first."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    order = np.argsort(np.hypot(pts[:, 0] - prefer[0], pts[:, 1] - prefer[1]), kind="stable")
    return tuple((float(pts[i, 0]), float(pts[i, 1])) for i in order[:count])


def _round(radius: float, centre, prefer) -> tuple:
    """Points round a circle on the plane, nearest to prefer first."""
    a = np.linspace(0.0, 2.0 * math.pi, ROUND_POINTS, endpoint=False)
    return _nearest(np.stack((centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)), axis=1), prefer)


def _kind_at(frame: Frame, kind: int) -> Target | None:
    pool = frame.world.enemies
    live = pool.live()
    live = live[pool.kind[live] == kind]
    if not live.size:
        return None
    pos, _ = scene.blended(pool, live, frame.alpha)
    return Target("plane", _nearest(pos, _ship_at(frame) or _look_at(frame.view)))


def _hud_box(rows: np.ndarray) -> tuple[float, float, float, float]:
    """The box round some HUD rows' strokes: left, top, right, bottom (px)."""
    r = rows[:, 4]
    return (float(np.minimum(rows[:, 0], rows[:, 2]).min() - r.max()), float(np.minimum(rows[:, 1], rows[:, 3]).min() - r.max()),
            float(np.maximum(rows[:, 0], rows[:, 2]).max() + r.max()), float(np.maximum(rows[:, 1], rows[:, 3]).max() + r.max()))


def score_box(score: int, width: int, height: int) -> tuple[float, float, float, float]:
    """Where the HUD writes the score's number (screens._score_block lays it out)."""
    s = height / 1080.0
    m = screens.MARGIN * s
    return _hud_box(hud.text(f"{score:,}", m, m + 26 * s, screens.NUMBER * s, screens.WHITE))


def meter_box(world: World, width: int, height: int) -> tuple[float, float, float, float] | None:
    """Where the HUD draws the second weapon's meter (screens.weapon_meter), or None without one."""
    rows = screens.cat(screens.weapon_meter(world, width, height))
    return _hud_box(rows) if len(rows) else None


def _beside(box, height: int) -> tuple[float, float]:
    """Where a HUD thing's marker goes: its ring just right of the thing's box, half way down it."""
    return box[2] + (MARK_RING + MARK_BESIDE) * height / 1080.0, 0.5 * (box[1] + box[3])


def _pin_ring(frame: Frame) -> Target:
    return Target("ring")


def _pin_shadow(frame: Frame) -> Target:
    return Target("shadow")


def _pin_bright_side(frame: Frame) -> Target | None:
    """The disk where its gas comes straight at the camera, at its hottest radius: the shader's
    gas turns along (-z, x), so that is at (cz, -cx) from the hole, the camera at (cx, cz)."""
    cx, cz = float(frame.view.pos.x), float(frame.view.pos.z)
    n = math.hypot(cx, cz)
    if n < 1e-6:
        return None
    r = DISK_BRIGHT * frame.world.rs
    return Target("plane", ((r * cz / n, -r * cx / n),))


def _pin_flare(frame: Frame) -> Target | None:
    """The brightest flare, where the orbit has carried it (the shader's flareGlow)."""
    best = None
    for i in range(FLARES):
        angle, age, strength, radius = frame.uniforms[f"uFlares[{i}]"]
        linger = frame.uniforms.get(f"uFlareLinger[{i}]", 0.0)     # a torn enemy's fades more slowly (moments.linger)
        light = strength * flare_life(age) * math.exp(age * linger) if age >= 0.0 else 0.0
        if light > FLARE_SHOWN and (best is None or light > best[0]):
            best = (light, angle, age, radius)
    if best is None:
        return None
    _, angle, age, radius = best
    a = angle + math.sqrt(0.5 / radius ** 3) * frame.spin * age
    r = radius * frame.world.rs
    return Target("plane", ((r * math.cos(a), r * math.sin(a)),))


def _pin_ship(frame: Frame) -> Target | None:
    at = _ship_at(frame)
    return None if at is None else Target("plane", (at,))


def _pin_score(frame: Frame) -> Target:
    return Target("hud", (_beside(score_box(frame.score, frame.width, frame.height), frame.height),))


def _pin_exhaust(frame: Frame) -> Target | None:
    """The engine trail where it was laid EXHAUST_AGE ago, between the nozzles; just behind them
    if the trail has nothing that old."""
    w = frame.world
    if not w.player_alive:
        return None
    ex, ey = np.mean(np.asarray(frame.engines, dtype=float).reshape(-1, 2), axis=0)
    fx = frame.fx
    n = getattr(fx, "trail_n", 0)
    if n and not fx.trail_broken:              # the samples of this life's run (render/fx.py's trail)
        run = fx.trail_run[:n] == fx.trail_run_id
    else:
        run = np.zeros(0, dtype=bool)
    if run.any():
        idx = np.flatnonzero(run)
        i = int(idx[np.argmin(np.abs(fx.trail_age[idx] - EXHAUST_AGE))])
        pos, ang = fx.trail_pos[i], float(fx.trail_ang[i])
    else:
        p, a = scene.blended(w.ship, np.array([0]), frame.alpha)
        pos, ang = p[0], float(a[0])
    c, s = math.cos(ang), math.sin(ang)
    return Target("plane", ((float(pos[0] + ex * c - ey * s), float(pos[1] + ex * s + ey * c)),))


def _pin_edge(frame: Frame) -> Target:
    prefer = _ship_at(frame) or _look_at(frame.view)
    return Target("plane", _round(frame.world.tuning.arena_radius, (0.0, 0.0), prefer))


def _pin_ripple(frame: Frame) -> Target | None:
    """The ripple's crest, where the pause caught it. The shader's push is nothing at the crest
    itself, so pick's landing is where it shows."""
    radius, strength, _ = frame.uniforms["uRipple"]
    r = radius * frame.world.rs
    if radius < 0.0 or strength < RIPPLE_SHOWN or r > RIPPLE_REACH:
        return None
    return Target("plane", _round(r, (0.0, 0.0), _ship_at(frame) or _look_at(frame.view)))


def _pin_shock(frame: Frame) -> Target | None:
    """The shock wave's front, the side toward the hole first, where the lens bends it most, but
    no nearer than SHOCK_INNER."""
    if frame.uniforms["uShockPush"] <= 0.0:
        return None
    x, z, front, _ = frame.uniforms["uShock"]
    rs = frame.world.rs
    if front * rs < SHOCK_SHOWN:
        return None
    points = [p for p in _round(front * rs, (x * rs, z * rs), (0.0, 0.0)) if math.hypot(*p) >= SHOCK_INNER * rs]
    return Target("plane", tuple(points)) if points else None


def _pin_stretched(frame: Frame) -> Target | None:
    """The body drawn most stretched, if any is stretched enough to see: the ship, an enemy (not
    the Giant, which has its own pin) or a rock."""
    w = frame.world
    places = []
    at = _ship_at(frame)
    if at is not None:
        places.append(np.array([at]))
    live = w.enemies.live()
    live = live[w.enemies.kind[live] != GIANT]
    for pool, idx in ((w.enemies, live), (w.rocks, w.rocks.live())):
        if idx.size:
            places.append(scene.blended(pool, idx, frame.alpha)[0])
    if not places:
        return None
    pos = np.concatenate(places)
    along = tides.columns(pos, *tides.of(w))[:, 1]
    order = [i for i in np.argsort(-along, kind="stable") if along[i] >= STRETCH_SHOWN]
    if not order:
        return None
    return Target("plane", tuple((float(pos[i, 0]), float(pos[i, 1])) for i in order))


def _pin_belt(frame: Frame) -> Target | None:
    rocks = frame.world.rocks
    live = rocks.live()
    live = live[debris.herded(rocks, live)] if live.size else live
    if not live.size:
        return None
    pos, _ = scene.blended(rocks, live, frame.alpha)
    return Target("plane", _nearest(pos, _ship_at(frame) or _look_at(frame.view)))


def _pin_beam(frame: Frame) -> Target | None:
    """The band's middle in its sweep; while it warns, where the sweep will stop."""
    w = frame.world
    b = w.beam
    if b.phase == sim_beam.SWEEP:
        offset = b.offset
    elif b.phase == sim_beam.WARN:
        offset = b.end
    else:
        return None
    path = sim_beam.path(b, offset, w.rs, w.tuning.arena_radius)
    if path is None or len(path) < 2:
        return None
    return Target("plane", _nearest(path, _look_at(frame.view)))


def _pin_lane(frame: Frame) -> Target | None:
    """The safe lane behind the hole, LANE_AT of the way along it, while the beam warns or sweeps
    and the lane is there to draw (render/beam.py outlines it from CORE_U r_s behind the hole)."""
    w = frame.world
    b = w.beam
    if b.phase not in (sim_beam.WARN, sim_beam.SWEEP):
        return None
    arena = w.tuning.arena_radius
    along, half = sim_beam.safe_lane(w.rs, w.tuning.ship_radius, beam_look.CORE_U * w.rs, arena * beam_look.LANE_REACH)
    if len(along) < 2 or float(half.min()) <= 0.0:
        return None
    u = float(along[0]) + LANE_AT * (float(along[-1]) - float(along[0]))
    d = sim_beam.direction(b)
    return Target("plane", ((float(d[0] * u), float(d[1] * u)),))


def _pin_companion(frame: Frame) -> Target | None:
    if frame.companion is None:
        return None
    return Target("companion", ((frame.companion[0], frame.companion[1]),))


def _pin_lance(frame: Frame) -> Target | None:
    """The lance's light, from the middle of its path outward."""
    pts = frame.world.lance_points
    if len(pts) < 2:
        return None
    order = np.argsort(np.abs(np.arange(len(pts)) - 0.5 * (len(pts) - 1)), kind="stable")
    return Target("plane", tuple((float(pts[i, 0]), float(pts[i, 1])) for i in order))


def _pin_meter(frame: Frame) -> Target | None:
    box = meter_box(frame.world, frame.width, frame.height)
    return None if box is None else Target("hud", (_beside(box, frame.height),))


PIN_TARGETS = {
    "ring": _pin_ring, "shadow": _pin_shadow, "bright_side": _pin_bright_side, "flare": _pin_flare,
    "ship": _pin_ship, "score": _pin_score, "exhaust": _pin_exhaust, "edge": _pin_edge, "ripple": _pin_ripple,
    "shock": _pin_shock, "stretched": _pin_stretched, "giant": lambda f: _kind_at(f, GIANT), "belt": _pin_belt,
    "orbiter": lambda f: _kind_at(f, ORBITER), "beam": _pin_beam, "shade": lambda f: _kind_at(f, SHADE),
    "lane": _pin_lane, "companion": _pin_companion, "lance": _pin_lance, "meter": _pin_meter,
}


def targets(page: Page, frame: Frame) -> list[Target]:
    """The things the page marks that are in the world now, each as a Target."""
    out = []
    for pin in page.pins:
        t = PIN_TARGETS[pin](frame)
        if t is not None:
            out.append(t)
    return out


def _swallowed_by_companion(frame: Frame, px: float, py: float) -> bool:
    """The ray through this pixel ends in the companion: the pixel is on its shadow."""
    cx, cz, size = frame.companion
    rs = frame.world.rs
    view = frame.view
    d = view.ray(*camera.pixel_to_ndc(px, py, frame.width, frame.height), frame.width / frame.height)
    ray = lens.follow_companion(view.pos / rs, d, (cx / rs, 0.0, cz / rs, size / rs))
    return ray.status == "captured" and ray.by == "companion"


def find_mark(target: Target, frame: Frame, edges: dict | None = None) -> tuple[float, float] | None:
    """The pixel a target's marker rings, or None where it gets none: not found, off the frame,
    or under the panel. edges: the shadow's edges found so far in this search, by direction, so
    the ring and the shadow share theirs (with both holes each takes a few milliseconds).
    - "plane": camera.find_pixel, through both holes as drawn, for each of the target's places
      whose straight projection is shown and that is MARK_INNER or more from the hole, best
      first, MARK_TRIES at most.
    - "companion": a ray aimed at the companion's centre falls straight into it, so no pixel's
      pick lands there. It is searched for with the main hole's bending alone, and kept only
      where that pixel's ray, followed with both holes, does fall into the companion.
    - "ring": the main hole's shadow ends there (camera.shadow_edge), straight up the frame from
      the hole's centre: the shader draws the photon ring at that edge.
    - "shadow": the middle of the shadow, half way between its edges above and below the centre.
    - "hud": beside where the HUD lays the thing out (_beside)."""
    view, w, h, rs = frame.view, frame.width, frame.height, frame.world.rs
    edges = {} if edges is None else edges

    def edge(toward: tuple[float, float]) -> tuple[float, float] | None:
        if toward not in edges:
            edges[toward] = camera.shadow_edge(view, w, h, rs, toward, frame.companion)
        return edges[toward]

    p = None
    if target.kind == "plane":
        tries = 0
        for x, z in target.points:
            if math.hypot(x, z) < MARK_INNER * rs or not _straight_shown(frame, x, z):
                continue
            p = camera.find_pixel(view, x, z, w, h, rs, frame.companion)
            if p is not None and shown(*p, w, h):
                return p
            tries += 1
            if tries >= MARK_TRIES:
                break
        return None
    if target.kind == "companion":
        x, z = target.points[0]
        p = camera.find_pixel(view, x, z, w, h, rs, None)
        if p is not None and not _swallowed_by_companion(frame, *p):
            p = None
    elif target.kind == "ring":
        p = edge(UP)
    elif target.kind == "shadow":
        up, down = edge(UP), edge(DOWN)
        if up is not None and down is not None:
            p = 0.5 * (up[0] + down[0]), 0.5 * (up[1] + down[1])
    elif target.kind == "hud":
        p = target.points[0]
    return p if p is not None and shown(*p, w, h) else None


def find_marks(page: Page, frame: Frame, wanted: list[Target] | None = None) -> list[tuple[float, float]]:
    """The pixels the page's markers ring now, one for each thing found on the frame. wanted: the
    page's targets, if they are already known."""
    edges: dict = {}
    out = []
    for t in targets(page, frame) if wanted is None else wanted:
        p = find_mark(t, frame, edges)
        if p is not None:
            out.append(p)
    return out


def _view_key(view: View) -> tuple:
    """The view, rounded so that a change too small to move a marker by more than about 0.03 px
    (a thousandth of a u in its place, 1e-5 in its directions, from 20 u off or more) doesn't count."""
    v = (view.pos, view.forward, view.up)
    return tuple(round(float(c), 3 if i == 0 else 5) for i, vec in enumerate(v) for c in vec) + (round(view.fov, 3),)


def opening_page(frame: Frame) -> int:
    """The page the overlay opens at: what is on screen.
    1. the lance's light in the frame, or the pulse's shock wave: the weapon's page;
    2. a boss alive: the Orbiter's, the Shade's or the Giant's;
    3. the sector's hazard, by what is in the world rather than the sector's number: the belt's
       rocks, the beam in its sweep, or the companion;
    4. a second weapon taken: its page;
    5. otherwise the first page, bent light."""
    w = frame.world
    pts = w.lance_points
    if len(pts) > 1 and any(in_frame(*camera.ndc_to_pixel(*p, frame.width, frame.height), frame.width, frame.height)
                            for p in (frame.view.project(float(x), float(z), frame.width / frame.height) for x, z in pts)
                            if p is not None):
        return page_index("weapons")
    if frame.uniforms["uShockPush"] > 0.0:
        return page_index("shock")
    live = w.enemies.live()
    kinds = set(int(k) for k in w.enemies.kind[live])
    for kind, key in ((ORBITER, "orbit"), (SHADE, "shadow"), (GIANT, "tides")):
        if kind in kinds:
            return page_index(key)
    rocks = w.rocks.live()
    if rocks.size and bool(debris.herded(w.rocks, rocks).any()):
        return page_index("belt")
    if w.beam.phase == sim_beam.SWEEP:
        return page_index("beam")
    if w.second is not None:
        return page_index("two_holes")
    if w.weapon is not None:
        return page_index("weapons")
    return page_index("bent_light")


class Overlay:
    """The overlay while it is open (Game.overlay): the page shown, and the grey-box switches as
    they were when it opened, which every way out and every turn of the page puts back. It keeps
    the markers found for the page with what they were found for (the page, the view, the
    frame's size, the hole and the things marked), and searches again whenever any of those
    changes: every frame while the camera still eases after the pause, and not again once it
    has settled."""

    def __init__(self, page: int, opened: Switches):
        self.page = page
        self.opened = opened
        self.found_for: tuple | None = None
        self.marks: list[tuple[float, float]] = []
        self.searches = 0               # how many searches it has made (tests and tools)

    def marks_for(self, frame: Frame) -> list[tuple[float, float]]:
        page = PAGES[self.page]
        wanted = targets(page, frame)
        key = (self.page, _view_key(frame.view), frame.width, frame.height, round(frame.world.rs, 9),
               frame.companion, tuple(wanted))
        if key != self.found_for:
            self.marks = find_marks(page, frame, wanted)
            self.found_for = key
            self.searches += 1
        return self.marks


# ------------------------------------------------------------------ the panel
def panel_height() -> float:
    """The panel's height, the same for every page (px at 1080)."""
    return (PANEL_PAD + TITLE_SIZE + NAME_GAP + NAME_SIZE + LINES_GAP + (MOST_LINES - 1) * LINE_STEP + LINE_SIZE
            + 2 * (KEYS_GAP + KEYS_SIZE) + PANEL_PAD)


def panel_box(width: int, height: int) -> tuple[float, float, float, float]:
    """The panel: left, top, right, bottom (px)."""
    s = height / 1080.0
    left, top = PANEL_LEFT * s, PANEL_TOP * s
    return left, top, left + PANEL_WIDTH * s, top + panel_height() * s


def text_width(width: int, height: int) -> float:
    """How wide a line may be inside the panel (px)."""
    return (PANEL_WIDTH - 2 * PANEL_PAD) * height / 1080.0


def keys_line(page: Page, gamepad: bool) -> str:
    """The panel's keys: the font has < and > but no arrows."""
    show = ("A SHOW ME" if gamepad else "SPACE SHOW ME") if page.show else ""
    close = "BACK CLOSE" if gamepad else "I CLOSE"
    return "     ".join(part for part in ("< > PAGES", show, close) if part)


def show_parts(page: Page, now: Switches, opened: Switches) -> list[tuple[str, bool]]:
    """The show-me line's choices, each with whether it is on: what the switch is turned to."""
    step = show_step(page, now, opened)
    return [(f"{SWITCH_NAMES[name]} {'ON' if flip(name, getattr(opened, name)) else 'OFF'}", k == step)
            for k, name in enumerate(page.show, 1)]


def _ring(px: float, py: float, r: float, size: float) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * math.pi, MARK_SIDES + 1)
    return hud.polyline(np.stack((px + r * np.cos(a), py + r * np.sin(a)), axis=1), size, MARK_COLOUR,
                        weight=MARK_WEIGHT)


def marker_rows(marks, width: int, height: int) -> np.ndarray:
    """A thin line from the panel's nearest edge to a small ring round each marked pixel."""
    s = height / 1080.0
    left, top, right, bottom = panel_box(width, height)
    r, size = MARK_RING * s, MARK_SIZE * s
    out = []
    for px, py in marks:
        out.append(_ring(px, py, r, size))
        sx, sy = min(max(px, left), right), min(max(py, top), bottom)
        gap = math.hypot(px - sx, py - sy)
        if gap > r + 2.0 * s:
            ex, ey = px - (px - sx) * r / gap, py - (py - sy) * r / gap
            out.append(hud.polyline([(sx, sy), (ex, ey)], size, MARK_COLOUR))
    return screens.cat(out)


def rows(overlay: Overlay, now: Switches, gamepad: bool, marks, width: int, height: int) -> np.ndarray:
    """The overlay's HUD rows: the panel, on a dark plate like the pick screen's cards, and the
    markers. The panel holds the page's name, its lines, its number out of all of them, its show
    me if it has one, and one line of keys."""
    page = PAGES[overlay.page]
    s = height / 1080.0
    left, top, right, bottom = panel_box(width, height)
    pad = PANEL_PAD * s
    x, x_right = left + pad, right - pad
    y = top + pad
    out = [screens._plate(left, top, right, bottom, s, 1.0),
           hud.text("HOW IT WORKS", x, y, TITLE_SIZE * s, screens.DIM),
           hud.text(f"{overlay.page + 1} / {len(PAGES)}", x_right, y, TITLE_SIZE * s, screens.DIM, "right")]
    y += (TITLE_SIZE + NAME_GAP) * s
    out.append(hud.text(page.name, x, y, NAME_SIZE * s, screens.WHITE, weight=1.1))
    y += (NAME_SIZE + LINES_GAP) * s
    for i, line in enumerate(page.lines):
        out.append(hud.text(line, x, y + i * LINE_STEP * s, LINE_SIZE * s, LINE_COLOUR))
    y = bottom - pad - KEYS_SIZE * s
    out.append(hud.text(keys_line(page, gamepad), x, y, KEYS_SIZE * s, screens.CYAN))
    if page.show:
        y -= (KEYS_GAP + KEYS_SIZE) * s
        out.append(hud.text("SHOW ME", x, y, KEYS_SIZE * s, screens.DIM))
        at = x + font.measure("SHOW ME     ", KEYS_SIZE * s)
        for label, on in show_parts(page, now, overlay.opened):
            out.append(hud.text(label, at, y, KEYS_SIZE * s, screens.GOLD if on else screens.DIM))
            at += font.measure(label + "     ", KEYS_SIZE * s)
    out.append(marker_rows(marks, width, height))
    return screens.cat(out)
