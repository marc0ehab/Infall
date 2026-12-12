"""What the screen shows in each state of the game: the title, play, pause and game over.

Game (app.py) owns the state, the world and the camera. This module turns them into things
to draw, and keeps only short-lived messages:
- HUD rows (render/hud.py), in image pixels: score, wave, ships, hull, banners and prompts;
- play-plane rows (render/scene.py), in world units, so they are seen through the lens like
  everything else: the title, score pop-ups where enemies die, and the title's letters
  falling into the hole when a run starts.

Sizes are given for a 1080-pixel-tall image and scaled to the real height. Everything is
placed from the image's edges, so other screen shapes work too. No OpenGL here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .render import font, hud, scene, ships
from .render.camera import View, orbit_view
from .render.plane import Inset
from .sim import companion, difficulty, gravity, sectors, tear, upgrades, waves, weapons
from .sim.kinds import (BEAM_WARNS, BOSS_FALLS, BOSS_KINDS, BRUTE, DART, DRONE, ENEMY_NAMES, GIANT, GUNNER, ORBITER,
                        SHADE)
from .sim.world import World

TITLE, PLAYING, PAUSED, GAME_OVER = "title", "playing", "paused", "game over"

# --- Colours. HUD colours are display values (0..1); plane colours are linear and may glow.
WHITE = (0.93, 0.96, 1.0)
CYAN = (0.5, 0.84, 1.0)
DIM = (0.45, 0.58, 0.72)
GOLD = (1.0, 0.8, 0.4)
RED = (1.0, 0.38, 0.34)
PULSAR_COLOUR = (0.72, 0.62, 1.0)     # the pulsar's beam (render/beam.py), as a HUD colour
KIND_COLOUR = {DRONE: (1.0, 0.58, 0.3), DART: (1.0, 0.45, 0.95), GUNNER: (0.62, 1.0, 0.38), BRUTE: (1.0, 0.36, 0.32),
               ORBITER: (1.0, 0.8, 0.35), GIANT: (1.0, 0.55, 0.3), SHADE: PULSAR_COLOUR}
COMPANION_COLOUR = (1.0, 0.72, 0.5)   # the companion's warm photon ring (blackhole.frag), as a HUD colour
LEVEL_COLOUR = {"cadet": (0.45, 1.0, 0.75), "pilot": CYAN, "veteran": GOLD, "event_horizon": RED}
TITLE_GLOW = (1.4, 2.4, 3.4)          # the title on the plane
POPUP_GLOW = (3.0, 2.2, 0.8)          # points for a kill
SWALLOW_GLOW = (1.8, 1.1, 3.4)        # points for an enemy lured into the hole

# --- Sizes, in pixels of a 1080-pixel-tall image
MARGIN = 40
LABEL = 15            # small labels such as "SCORE"
NUMBER = 36           # the score and the wave number
MULTIPLIER = 20
BANNER = 56
BANNER_SUB = 22
TIP = 17
PROMPT = 24
SMALL = 14
CHAIN_BAR = 140       # length of the bar that fills toward the next multiplier
SHIPS_SHOWN = 10      # the ships row's icons at most; past that, a count of the rest follows, such as "+16"
METER_UP = 36         # the second weapon's meter: its pips' middle, this far above the hull's pips'...
METER_PIPS = 76       # ...and they start this far right of the margin, clear of the weapon's name
METER_COLOUR = GOLD   # a charge ready, and the part of the refilling one that has come back
METER_FILLING = 0.6   # how bright that part is, so a charge still coming never reads as one ready
METER_FLASH = 0.5     # s a charge that has just come back flashes: toward white and heavier, easing to its gold
METER_FLASH_WEIGHT = 1.9    # how heavy its pip is at the flash's start
METER_DRY = 0.35      # s the empty pips and the weapon's name show red after a press with no charge ready

# --- The title, written on the plane north of the hole so the lens bends it
TITLE_TEXT = "INFALL"
TITLE_AT = (0.0, -27.0)     # (x, z) of the top of the title (u)
TITLE_SIZE = 10.0           # cap height (u)
TITLE_LOOK = (0.0, -7.0, 64.0)          # the title camera looks at this x, z from this distance (u)...
TITLE_ELEVATION = (11.0, 18.0)          # ...drifting between these heights (degrees): lower bends the title more...
TITLE_SWAY = 7.0                        # ...and this far either side of due south (degrees),
TITLE_DRIFT = 30.0                      # once every this many seconds, so the lens visibly slides over the letters
TAGLINE = "EVERYTHING FALLS IN EVENTUALLY"
TAGLINE_TOP = 0.598         # the tagline's top, as a share of the image's height: on the disk's lower rim, over the menu
TAGLINE_SIZE = 20           # its cap height, in pixels of a 1080-pixel-tall image
START_PROMPT = "CLICK OR PRESS SPACE TO START"
WEAPON_CONTROL = "E OR RIGHT CLICK WEAPON"     # the second weapon's button, on the title's and the pause screen's lines
CONTROLS = f"WASD MOVE     MOUSE AIM     CLICK FIRE     {WEAPON_CONTROL}     SHIFT BOOST     ESC PAUSE"
PAUSE_CONTROLS = (f"ESC OR P TO GO ON     Q TO QUIT TO THE TITLE     ARROWS CHOOSE     {WEAPON_CONTROL}"
                  "     I HOW IT WORKS")      # the how-it-works overlay (overlay.py)

# --- The hangar: the title's menu. Sizes in pixels of a 1080-pixel-tall image.
MENU_ROWS = ("MODE", "DIFFICULTY", "SHIP")       # the rows with a value and a line, top to bottom
ROW_MODE, ROW_DIFFICULTY, ROW_SHIP = range(len(MENU_ROWS))   # their numbers (Hangar.row); the sliders follow (VOLUME_ROW)
MENU_TOP = 0.6333           # the first row's top, as a share of the image's height: a row's step above 0.70, where
                            # the difficulty's row was before the mode's came in over it, so that row, the ship's,
                            # the preview and the sliders are where they were
MENU_STEP = 72              # from one row's top to the next
MENU_VALUE = 26             # the chosen value's cap height
MENU_BLURB = 14             # the line under each row...
MENU_BLURB_GAP = 16         # ...this far under its value
MENU_BAND_ABOVE = 12        # a row is its band, for hovering and clicks: from this far above its value's top down to
                            # the next row's band...
MENU_BAND_BELOW = 14        # ...and the last row's ends this far under its line
MENU_LEFT = 320             # the rows and sliders start this far left of the image's centre
MENU_VALUE_X = 60           # the values' centre, this far right of the image's centre
MENU_ARROW_GAP = 160        # from a value's centre to each of its arrows
MENU_ARROW = 10             # an arrow's half height
MENU_LABEL_X = 125          # the labels end this far left of the image's centre
MENU_HIT = 28               # a click this close to an arrow (either way) presses it
MENU_PROMPT = 0.90          # the start prompt's top, as a share of the height...
MENU_CONTROLS = 36          # ...and the controls line's, this far below it
MENU_UNCHOSEN = 0.7         # how bright a row or slider is drawn while another one is chosen (_dimmed)
HANGAR_ORBIT = 16.0         # the chosen ship circles the hole this far out (u)...
HANGAR_PERIOD = 34.0        # ...once every this many seconds (not a multiple of TITLE_DRIFT, so the title never repeats)...
HANGAR_SCALE = 2.4          # ...this many times its size in play...
HANGAR_TRAIL = 2.4          # ...with this many seconds of trail behind it
HANGAR_TRAIL_POINTS = 32
HANGAR_GLOW = 0.6           # its brightness: the preview shows the ship crisply; this one is for life
HANGAR_NEAR = (48.0, 68.0)  # degrees from the orbit's point nearest the camera: hidden within the first,
                            # whole beyond the second (near the camera it crossed the tagline)
HANGAR_FLASH = 0.6          # seconds the ship glows brighter after it's changed
# The preview: the chosen ship big and seen from straight above, beside the menu (plane.Inset)
PREVIEW_X = 300             # the box's left edge, this far right of the image's centre: clear of every blurb
PREVIEW_SIZE = 180          # the box's side
PREVIEW_DROP = -20          # the box's middle, this far below the middle of the ship row's value (above it, then):
                            # level with that row and the one over it
PREVIEW_HALF = 2.7          # world units from the box's centre to its edges; every ship's glow fits inside
PREVIEW_SWAY = 0.3          # radians the ship turns either way...
PREVIEW_PERIOD = 9.0        # ...once every this many seconds
PREVIEW_SPIN = 1.4          # radians it spins in through when it has just been chosen
PREVIEW_PAD = 2.35          # radius (u) of the dark pad it sits on...
PREVIEW_PAD_SHADE = 0.75    # ...and how much of the sky behind the pad it hides
PREVIEW_RIM = (0.10, 0.30, 0.45)    # the pad's rim, linear
PREVIEW_DIM = 0.75          # its brightness while another row than the ship's is chosen
PREVIEW_HULL = 0.45         # the hull's brightness and...
PREVIEW_HULL_HALO = 0.5     # ...halo, as shares of play's: a hull bright enough to read when small blooms to a blob this big
PREVIEW_ENGINES = 0.5       # the engines' glows, as a share of play's: at full they swallowed the lance's and the halo's rear

# --- The volume sliders: the title menu's last rows, and on the pause screen. Pixels of a 1080-pixel-tall image.
VOLUMES = ("music", "effects")  # the sliders, top to bottom: each sets the mixer's level of that name
VOLUME_STEPS = 10           # their notches: 0 to 100% in tens
VOLUME_ROW = len(MENU_ROWS)  # the title menu's row for the first slider, under the ship; the next is under it. They
                             # are laid out on their own (title_sliders) in the gap above the start prompt, which full
                             # menu rows would overrun
SLIDER_BELOW = 229          # on the title, the first slider's middle is this far below the first row's top...
SLIDER_STEP = 32            # ...and the next one this much further down
SLIDER_INSET = 30           # a track ends this far inside its arrows' tips
SLIDER_HIT = 12             # a press this close to a slider, up or down, lands on it: less than MENU_HIT and half of
                            # SLIDER_STEP, to stay clear of the ship row, the other slider and the start prompt
SLIDER_KNOB = 9             # the knob's half height
SLIDER_NUMBER = 14          # the level is written this far right of the right arrow's tip
PAUSE_TOP = 0.36            # "PAUSED"'s top, as a share of the height
PAUSE_SLIDER = 195          # the pause screen's first slider: its middle this far below "PAUSED"'s top...
PAUSE_SLIDER_HALF = 160     # ...and its arrows' tips this far either side of the image's centre

# --- Timing, in seconds of real time
BANNER_TIME = 2.6
BANNER_MIN = 1.2            # a banner shows at least this long before the next one replaces it
TIP_TIME = 5.0
FADE_IN = 0.25
FADE_OUT = 0.6
POPUP_TIME = 1.1
POPUP_SIZE = 1.4            # u
POPUP_RISE = 3.0            # u it drifts north (up the screen) while it fades
GAME_OVER_DELAY = 1.2       # the explosion plays out before the game-over text comes up
RESTART_LOCK = 1.6          # after game over, fire starts a new run only after this long
WIN_DELAY = 2.0             # the win screen's entrance starts this long after the win, or when the last banner has
                            # gone if that is later (win_since): the ship's jump and the world's win effect play first
WIN_LOCK = 1.4              # once its entrance has started, fire starts a new run only after this long (restart_lock)
WIN_IN = 0.4                # each of the win screen's lines takes this long to fade in and settle...
WIN_STAGGER = 0.12          # ...starting this long after the line above it
FALL_TIME = 6.0             # the title's letters are gone by then, swallowed or not
START_BLEND = 2.2           # seconds the camera takes to swoop from the title to the ship

TIPS = {
    DRONE: "DRONES CHASE YOU. LURE THEM INTO THE HOLE",
    DART: "DARTS AIM A RED LINE, THEN DASH ALONG IT. SIDESTEP",
    GUNNER: "GUNNERS ORBIT AND FIRE SLOW SHOTS THAT FALL TOWARD THE HOLE",
    BRUTE: "BRUTES SHRUG OFF SHOTS. SHOVE ONE INTO THE HOLE",
    ORBITER: "EACH HIT KNOCKS THE ORBITER LOWER. BELOW THE GOLD RING IT FALLS",   # the ring: render/bosses.py
    GIANT: "HITS DRAG THE GIANT DEEPER. TIDES TEAR IT OPEN. SHOOT ITS BARED CORE",   # sim/bosses.py
    SHADE: "THE SHADE HIDES IN THE HOLE'S SHADOW. PUSH IT INTO THE BEAM, THEN SHOOT",  # sim/bosses.py
}
# The banner when a boss is beaten (the "boss" event's BOSS_FALLS): what it does, and why
BEATEN = {ORBITER: ("FALLS", "BELOW THE INNERMOST STABLE ORBIT"),
          GIANT: ("BREAKS UP", "ITS CORE IS SHOT THROUGH"),
          SHADE: ("BURNS AWAY", "LIGHT GRAZING THE HOLE FALLS IN: THAT IS ITS SHADOW")}
BEAM_TIP = "LEAVE THE MARKED STRIP, OR TUCK IN BEHIND THE HOLE"     # at the pulsar's first warning (sim/beam.py)
BEAM_TIP_SUB = "NEW: THE PULSAR"
COMPANION_TIP = "A SECOND HOLE CIRCLES THE FIRST. KEEP CLEAR, AND LURE ENEMIES IN"   # sim/companion.py
COMPANION_TIP_SUB = "NEW: THE COMPANION"


def fade(now: float, start: float, length: float) -> float:
    """0 before start and after start + length, rising and falling at the ends."""
    t = now - start
    if t < 0.0 or t > length:
        return 0.0
    return max(0.0, min(1.0, t / FADE_IN, (length - t) / FADE_OUT))


def pulse(now: float, rate: float = 2.2) -> float:
    """A slow throb between 0.55 and 1, for prompts."""
    return 0.775 + 0.225 * math.sin(now * rate * math.pi)


def cat(parts: list[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else hud.empty()


def cat_plane(parts: list[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else scene.rows(0)


# ------------------------------------------------------------------ messages
@dataclass
class Message:
    text: str
    sub: str
    colour: tuple
    start: float
    length: float


@dataclass
class Popup:
    text: str
    x: float
    z: float
    start: float
    colour: tuple


class Messages:
    """Banners (top middle), tips about new enemies and hazards (bottom middle) and score pop-ups
    (on the plane), fed with the world's events. Times are the game's real-time clock."""

    def __init__(self):
        self.banners: list[Message] = []
        self.tips: list[Message] = []
        self.popups: list[Popup] = []
        self.seen: set[int] = set()
        self.beam_seen = False
        self.companion_seen = False
        self.boss: int | None = None    # the kind of the boss that came in last
        self.last_end = -math.inf       # when the newest banner ends (banners_end), kept once it has gone

    def _banner(self, text: str, sub: str, colour, now: float) -> None:
        start = now
        if self.banners:        # cut the one showing short, but let it be read first
            last = self.banners[-1]
            start = max(now, last.start + BANNER_MIN)
            last.length = min(last.length, start - last.start)
        self.banners.append(Message(text, sub, colour, start, BANNER_TIME))
        self.last_end = start + BANNER_TIME     # each cuts the one before short, so the newest ends last

    def _tip(self, text: str, sub: str, colour, now: float) -> None:
        """Queue a tip after the ones still showing."""
        start = max([now] + [t.start + t.length for t in self.tips])
        self.tips.append(Message(text, sub, colour, start, TIP_TIME))

    def feed(self, events, world: World, now: float) -> None:
        # A sector opens and closes in the same step as a wave starts or is cleared: one banner
        # each time, the sector's, which names the wave or carries its points.
        opening = {sectors.first_wave(int(e.value)) for e in events if e.kind == "sector_start"}
        # The wave a sector opens with: its first, or its last in a run started at its boss (--boss),
        # whose wave then gets its own banner too, naming the boss
        started = {sectors.number_of(int(e.value)): int(e.value) for e in events if e.kind == "wave_start"}
        closing = {sectors.first_wave(int(e.value) + 1) - 1: int(e.value) for e in events
                   if e.kind == "sector_clear" and not sectors.endless(int(e.value))}
        # A beaten boss is named by the boss killed among the same events (the Giant: World raises
        # its fall, then its kill, in one step), else by the boss that came in last (the Orbiter
        # falls before the hole takes it, and its wave may be cleared by the time a frame's events
        # are read), else by the sector's. The director's wave alone named no boss for the Giant in
        # the sandbox, nor when its kill cleared its wave in the same frame. Sandbox spawns never
        # reach here: the key spawns between frames, and the next step clears those events (app.py).
        killed = next((int(e.value) for e in events if e.kind == "kill" and int(e.value) in BOSS_KINDS), None)
        # The clear that wins the run gets no banner, and neither does a ship its points earn: the win
        # screen is its banner, and comes in once the banners before it have gone (win_since).
        winning = any(sectors.wins(world.tuning, number) for number in closing.values())
        for e in events:
            k = e.kind
            if k == "spawn" and int(e.value) in BOSS_KINDS:
                self.boss = int(e.value)
            if k == "sector_start":
                n = int(e.value)
                opens = started.get(n, sectors.first_wave(n))
                self._banner(sectors.at(n).name, f"{sectors.label(n)}     WAVE {opens}", WHITE, now)
                if sectors.at(n) is sectors.COMPANION and not self.companion_seen:
                    self.companion_seen = True
                    self._tip(COMPANION_TIP, COMPANION_TIP_SUB, COMPANION_COLOUR, now)
            elif k == "wave_start":
                n = int(e.value)
                if n not in opening:
                    boss = sectors.boss_of(n) if world.tuning.campaign else None
                    sub = (f"BOSS: THE {ENEMY_NAMES[boss].upper()}" if boss is not None
                           else "HEAVY WAVE" if waves.brute_count(n) else "")
                    self._banner(f"WAVE {n}", sub, WHITE, now)
            elif k == "boss" and int(e.value) == BOSS_FALLS:
                boss = killed if killed is not None else self.boss
                if boss is None:            # a fall fed with no arrival seen: the sector's boss
                    boss = sectors.sector_of(world.director.wave).boss
                name = ENEMY_NAMES[boss].upper() if boss is not None else "BOSS"
                does, why = BEATEN.get(boss, BEATEN[ORBITER])
                self._banner(f"THE {name} {does}", why, GOLD, now)
            elif k == "wave_clear":
                n = int(e.value)
                scale = world.tuning.hole_growth_scale
                grows = world.tuning.waves and waves.hole_growth(n + 1, scale) > waves.hole_growth(n, scale)
                if n in closing and sectors.wins(world.tuning, closing[n]):
                    continue
                title = f"{sectors.label(closing[n])} CLEAR" if n in closing else f"WAVE {n} CLEAR"
                self._banner(title, f"+{e.points:,}" + ("     THE HOLE GROWS" if grows else ""), CYAN, now)
            elif k == "extra_life":
                if not winning:
                    self._banner("EXTRA SHIP", "", GOLD, now)
            elif k == "player_swallowed":
                self._banner("SWALLOWED", "", RED, now)
            elif k == "spawn" and int(e.value) not in self.seen:
                kind = int(e.value)
                self.seen.add(kind)
                self._tip(TIPS[kind], f"NEW: {ENEMY_NAMES[kind].upper()}", KIND_COLOUR[kind], now)
            elif k == "beam" and int(e.value) == BEAM_WARNS and not self.beam_seen:
                self.beam_seen = True
                self._tip(BEAM_TIP, BEAM_TIP_SUB, PULSAR_COLOUR, now)
            elif k in ("kill", "swallow", "torn") and e.points > 0:
                x, z = e.x, e.z
                colour = POPUP_GLOW
                if k != "kill":         # it went in at a hole, which hides it: show it outside. A torn one
                    cx, cz, hole_rs = 0.0, 0.0, world.rs     # pops up as a swallow's does, by the hole that tore it
                    second = world.second
                    if tear.by_companion(second, x, z, world.rs, world.gm) if k == "torn" else \
                            companion.took(second, x, z):
                        cx, cz, hole_rs = second.x, second.z, second.rs      # the companion took it
                    r = max(math.hypot(x - cx, z - cz), 1e-6)
                    out = max(r, 5.0 * hole_rs)
                    x, z, colour = cx + (x - cx) / r * out, cz + (z - cz) / r * out, SWALLOW_GLOW
                self.popups.append(Popup(f"{e.points:,}", x, z, now, colour))
        self._forget(now)

    def banners_end(self) -> float:
        """The clock time the last banner, showing or still to come, will have gone, or went; -inf
        before the first. It is kept after _forget has dropped the banner, so the win screen's clock
        (win_since) runs on from that moment instead of jumping to the time since the win."""
        return self.last_end

    def _forget(self, now: float) -> None:
        self.banners = [b for b in self.banners if b.start + b.length > now]
        self.tips = [t for t in self.tips if t.start + t.length > now]
        self.popups = [p for p in self.popups if p.start + POPUP_TIME > now]

    def hud_rows(self, now: float, width: int, height: int) -> np.ndarray:
        s = height / 1080.0
        out = []
        for b in self.banners:
            f = fade(now, b.start, b.length)
            if f > 0.0:
                y = height * 0.2
                out.append(hud.text(b.text, width / 2, y, BANNER * s, b.colour, "center", f, weight=1.1))
                out.append(hud.text(b.sub, width / 2, y + (BANNER + 24) * s, BANNER_SUB * s, DIM, "center", f))
        for t in self.tips:
            f = fade(now, t.start, t.length)
            if f > 0.0:
                y = height - (MARGIN + 70) * s
                out.append(hud.text(t.sub, width / 2, y, LABEL * s, t.colour, "center", f))
                out.append(hud.text(t.text, width / 2, y + 28 * s, TIP * s, WHITE, "center", f))
        return cat(out)

    def plane_rows(self, now: float) -> np.ndarray:
        out = []
        for p in self.popups:
            t = (now - p.start) / POPUP_TIME
            if 0.0 <= t <= 1.0:
                f = min(1.0, (1.0 - t) / 0.4)
                out.append(scene.plane_text(p.text, p.x, p.z - 2.0 - POPUP_RISE * t, POPUP_SIZE,
                                            np.array(p.colour) * f, opacity=f))
        return cat_plane(out)


# ------------------------------------------------------------------ the title on the plane
def title_plane() -> np.ndarray:
    return scene.plane_text(TITLE_TEXT, *TITLE_AT, TITLE_SIZE, TITLE_GLOW, weight=1.2)


def title_view(t: float) -> View:
    """The title camera at time t (s): it drifts slowly, so the hole's lens slides over the title."""
    phase = 2.0 * math.pi * t / TITLE_DRIFT
    low, high = TITLE_ELEVATION
    elevation = low + (high - low) * (0.5 + 0.5 * math.cos(phase))
    return orbit_view(*TITLE_LOOK, elevation, TITLE_SWAY * math.sin(phase))


# ------------------------------------------------------------------ the hangar (the title's menu)
@dataclass(frozen=True)
class Mode:
    """One of the title's modes: which game a run is."""
    key: str                # never changes meaning: settings.json and the best scores name a mode by it
    name: str               # what the menu shows
    blurb: str              # the line under it
    endless: bool           # what a run's Tuning.endless is set to (sim/sectors.py)


# Their lines are no wider than the levels': a press on a line's end must still land in its row (menu_hit)
CAMPAIGN = Mode("campaign", "CAMPAIGN", "Four sectors. Beat the Giant to win", False)
ENDLESS = Mode("endless", "ENDLESS", "The sectors never end. Play for the score", True)
MODES = (CAMPAIGN, ENDLESS)     # the MODE row's order; the first is where a new player starts


def mode_of(tuning) -> Mode:
    """The mode a run with this Tuning is played in, for its best score."""
    return ENDLESS if tuning.endless else CAMPAIGN


@dataclass
class Hangar:
    """The title's menu: the chosen row (ROW_MODE, ROW_DIFFICULTY, ROW_SHIP, then the sliders from
    VOLUME_ROW: music, effects) and the chosen mode, difficulty, ship and volumes. The pause
    screen's sliders set the same volumes. The real game keeps the choices between games
    (settings.py); the row isn't kept."""
    row: int = 0
    mode: int = 0                       # its place in MODES: the campaign to start with
    level: int = difficulty.LEVELS.index(difficulty.DEFAULT)
    ship: int = 0
    changed: float = -math.inf          # clock time of the last change of difficulty or ship, for the ship's flash
    volumes: list[int] = field(default_factory=lambda: [VOLUME_STEPS] * len(VOLUMES))   # each slider's notch,
                                                                                         # in VOLUMES' order

    @property
    def chosen_mode(self) -> Mode:
        return MODES[self.mode]

    @property
    def chosen_level(self) -> difficulty.Difficulty:
        return difficulty.LEVELS[self.level]

    @property
    def chosen_ship(self) -> ships.ShipStyle:
        return ships.STYLES[self.ship]

    def change(self, row: int, by: int, now: float) -> None:
        """Move row's value by `by` places and make it the chosen row. The mode, the difficulty and
        the ship wrap around. The ship flashes when it or the difficulty changes; a change of mode
        leaves it be, and a volume stops at its ends."""
        self.row = row
        if row >= VOLUME_ROW:
            i = row - VOLUME_ROW
            self.set_volume(i, self.volumes[i] + by)
        elif row == ROW_MODE:
            self.mode = (self.mode + by) % len(MODES)
        elif row == ROW_DIFFICULTY:
            self.level = (self.level + by) % len(difficulty.LEVELS)
            self.changed = now
        else:
            self.ship = (self.ship + by) % len(ships.STYLES)
            self.changed = now

    def set_volume(self, i: int, steps: int) -> None:
        """Put volume slider i (VOLUMES[i]) on a notch; past either end it stays at that end."""
        self.volumes[i] = min(max(int(steps), 0), VOLUME_STEPS)

    def move_row(self, by: int) -> None:
        self.row = (self.row + by) % (VOLUME_ROW + len(VOLUMES))


@dataclass(frozen=True)
class MenuRow:
    """Where one row of the hangar's menu sits, in image pixels."""
    top: float              # the value's top
    middle: float           # the value's middle (and the arrows')
    value_x: float          # the value's centre
    left_x: float           # the left arrow's tip
    right_x: float          # the right arrow's tip
    label_x: float          # the label's right end
    band: tuple[float, float]   # the row's extent from top to bottom, blurb included; no two rows' overlap


def menu_rows(width: int, height: int) -> list[MenuRow]:
    """The hangar menu's layout; the drawing and the clicks both use it."""
    s = height / 1080.0
    cx = width / 2.0
    out = []
    last = len(MENU_ROWS) - 1
    for i in range(len(MENU_ROWS)):
        top = height * MENU_TOP + i * MENU_STEP * s
        vx = cx + MENU_VALUE_X * s
        below = MENU_STEP if i < last else MENU_VALUE + MENU_BLURB_GAP + MENU_BLURB + MENU_BAND_BELOW + MENU_BAND_ABOVE
        out.append(MenuRow(top, top + MENU_VALUE * s * 0.5, vx, vx - MENU_ARROW_GAP * s, vx + MENU_ARROW_GAP * s,
                           cx - MENU_LABEL_X * s, (top - MENU_BAND_ABOVE * s, top + (below - MENU_BAND_ABOVE) * s)))
    return out


def preview_box(width: int, height: int) -> tuple[float, float, float]:
    """The ship preview's box beside the menu, level with the ship row: left, top, size, in image
    pixels."""
    s = height / 1080.0
    size = PREVIEW_SIZE * s
    middle = menu_rows(width, height)[ROW_SHIP].middle + PREVIEW_DROP * s
    return width / 2.0 + PREVIEW_X * s, middle - size / 2.0, size


def menu_hit(px: float, py: float, width: int, height: int) -> tuple[int, int] | None:
    """Where a click at image pixel (px, py) lands on the hangar menu: (row, step), where step
    is -1 or 1 for an arrow (a click on the value or on the ship's preview counts as the right
    arrow) and 0 elsewhere in the row. A row's arrows and value are pressed only inside its own
    band, so a press never lands on the row above or below the one it is drawn in. None off the
    rows and the preview; a click there starts the run unless it is still on the menu's block
    (over_menu)."""
    s = height / 1080.0
    hit = MENU_HIT * s
    left, top, size = preview_box(width, height)
    if left <= px <= left + size and top <= py <= top + size:
        return ROW_SHIP, 1
    for i, r in enumerate(menu_rows(width, height)):
        lo, hi = r.band
        if not (lo <= py < hi and width / 2.0 - MENU_LEFT * s <= px <= r.right_x + hit):
            continue
        if abs(py - r.middle) <= hit:
            if abs(px - r.left_x) <= hit:
                return i, -1
            if abs(px - r.right_x) <= hit or r.left_x + hit < px < r.right_x - hit:
                return i, 1
        return i, 0
    return None


def _arrow(x: float, y: float, pointing: int, size: float, colour, fade: float = 1.0) -> np.ndarray:
    """A chevron with its tip at (x, y), pointing left (-1) or right (1)."""
    back = x - pointing * size * 0.8
    return hud.polyline([(back, y - size), (x, y), (back, y + size)], size * 1.6, colour, fade, weight=1.2)


def _dimmed(colour, by: float) -> tuple[float, ...]:
    """colour, by times as bright. The menu dims what isn't chosen this way rather than by fading
    it: a fade thins a stroke's dark backing as well (hud.frag), and faded labels sank into the
    bright nebula behind the menu."""
    return tuple(c * by for c in colour)


# ------------------------------------------------------------------ the volume sliders
@dataclass(frozen=True)
class Slider:
    """Where a volume slider sits, in image pixels; the drawing and the clicks both use it."""
    middle: float           # its height
    left: float             # the track's left end (nothing)...
    right: float            # ...and its right end (full)
    left_x: float           # the left arrow's tip
    right_x: float          # the right arrow's tip
    label_x: float          # the label's right end
    row_left: float         # its row starts here: hovering anywhere from here to the right arrow picks it
    hit: float              # a press this close to it, up or down, lands on it


def _slider(middle: float, left_x: float, right_x: float, label_x: float, row_left: float, s: float) -> Slider:
    inset = SLIDER_INSET * s
    return Slider(middle, left_x + inset, right_x - inset, left_x, right_x, label_x, row_left, SLIDER_HIT * s)


def title_sliders(width: int, height: int) -> list[Slider]:
    """The title's sliders, in VOLUMES' order: the menu's last rows, their labels and arrows in
    line with the rows above."""
    s = height / 1080.0
    first = menu_rows(width, height)[0]
    top = height * MENU_TOP + SLIDER_BELOW * s
    row_left = width / 2.0 - MENU_LEFT * s
    return [_slider(top + i * SLIDER_STEP * s, first.left_x, first.right_x, first.label_x, row_left, s)
            for i in range(len(VOLUMES))]


def pause_sliders(width: int, height: int) -> list[Slider]:
    """The pause screen's sliders, in VOLUMES' order, under the pause screen's lines."""
    s = height / 1080.0
    cx, half = width / 2.0, PAUSE_SLIDER_HALF * s
    label_x = cx - half - (MENU_LABEL_X + MENU_VALUE_X - MENU_ARROW_GAP) * s     # as far left of its arrow as the title's
    top = height * PAUSE_TOP + PAUSE_SLIDER * s
    return [_slider(top + i * SLIDER_STEP * s, cx - half, cx + half, label_x, label_x - 120 * s, s)
            for i in range(len(VOLUMES))]


def slider_share(sl: Slider, px: float) -> float:
    """How far along the track x = px is, from 0 at its left end to 1 at its right. Past an end
    it stays at that end, so a drag can run off the track."""
    return min(max((px - sl.left) / (sl.right - sl.left), 0.0), 1.0)


def slider_hit(sl: Slider, px: float, py: float) -> tuple[int, float | None] | None:
    """Where a press at image pixel (px, py) lands on a slider: (-1 or 1, None) on an arrow, which
    moves it a notch; (0, share) between the arrows, which takes hold of it there (slider_share);
    (0, None) elsewhere in its row, such as on the label. None off it."""
    if abs(py - sl.middle) > sl.hit or not sl.row_left <= px <= sl.right_x + sl.hit:
        return None
    if abs(px - sl.left_x) <= sl.hit:
        return -1, None
    if abs(px - sl.right_x) <= sl.hit:
        return 1, None
    if px > sl.left_x:
        return 0, slider_share(sl, px)
    return 0, None


def over_sliders(sliders: list[Slider], px: float, py: float) -> bool:
    """Whether a press at image pixel (px, py) is on the block a screen's sliders span: from the
    first one's reach up to the last one's reach down, across their rows. A press between two
    sliders lands on neither, but it is still on the menu, so it mustn't start a run."""
    first, last = sliders[0], sliders[-1]
    return first.middle - first.hit <= py <= last.middle + last.hit and first.row_left <= px <= first.right_x + first.hit


def over_menu(px: float, py: float, width: int, height: int) -> bool:
    """Whether a press at image pixel (px, py) is on the title menu's block: from the first row's
    top to the last slider's reach down, and from the rows' left to the ship's preview, so past
    the levels written beside the sliders. Every row's and slider's own presses are inside it,
    and the preview's are menu_hit's. One elsewhere on it, such as in the strip between the ship
    row and the first slider or on a level, lands on nothing, but it is still on the menu, so it
    mustn't start a run."""
    first, last = menu_rows(width, height)[0], title_sliders(width, height)[-1]
    return first.band[0] <= py <= last.middle + last.hit and last.row_left <= px <= preview_box(width, height)[0]


def slider_hud(sl: Slider, name: str, volume: int, muted: bool, on: bool, s: float) -> list[np.ndarray]:
    """A slider: its label (name, from VOLUMES), arrows and track, lit up to the knob, and the
    level written beside it (MUTED while the game is silent). on: it is the chosen one, so it is
    lit; the others are dimmed (_dimmed)."""
    lit = 1.0 if on else MENU_UNCHOSEN
    colour = _dimmed(CYAN if on else DIM, lit)
    y = sl.middle
    knob = sl.left + (sl.right - sl.left) * volume / VOLUME_STEPS
    out = [hud.text(name.upper(), sl.label_x, y - LABEL * s * 0.5, LABEL * s, colour, "right"),
           _arrow(sl.left_x, y, -1, MENU_ARROW * s, colour),
           _arrow(sl.right_x, y, 1, MENU_ARROW * s, colour),
           hud.bar(sl.left, y, sl.right - sl.left, SMALL * s, DIM, 0.35 * lit),     # the track alone stays faded: a faint guide
           hud.bar(sl.left, y, knob - sl.left, SMALL * s, _dimmed(DIM, lit) if muted else colour, weight=1.6),
           hud.polyline([(knob, y - SLIDER_KNOB * s), (knob, y + SLIDER_KNOB * s)], SMALL * s,
                        WHITE if on and not muted else _dimmed(DIM, lit), weight=1.6)]
    level = "MUTED" if muted else f"{round(100 * volume / VOLUME_STEPS)}%"
    out.append(hud.text(level, sl.right_x + SLIDER_NUMBER * s, y - SMALL * s * 0.5, SMALL * s,
                        _dimmed(RED if muted else DIM, lit), "left"))
    return out


def title_hud(hangar: Hangar, best: int, flight: str, width: int, height: int, now: float,
              muted: bool = False) -> np.ndarray:
    """best: the best score in the chosen mode on the chosen difficulty. muted: the game is silent
    (M, or no sound)."""
    s = height / 1080.0
    m = MARGIN * s
    cx = width / 2.0
    out = [hud.text(TAGLINE, cx, height * TAGLINE_TOP, TAGLINE_SIZE * s, DIM, "center")]
    mode, level, ship = hangar.chosen_mode, hangar.chosen_level, hangar.chosen_ship
    values = ((mode.name, mode.blurb, WHITE), (level.name, level.blurb, LEVEL_COLOUR[level.key]),
              (ship.name, ship.blurb, WHITE))             # in MENU_ROWS' order
    for i, (r, (name, blurb, colour)) in enumerate(zip(menu_rows(width, height), values)):
        on = i == hangar.row
        lit = 1.0 if on else MENU_UNCHOSEN          # the rows not chosen are dimmed (_dimmed)
        accent = _dimmed(CYAN if on else DIM, lit)
        out.append(hud.text(MENU_ROWS[i], r.label_x, r.middle - LABEL * s * 0.5, LABEL * s, accent, "right"))
        out.append(hud.text(name, r.value_x, r.top, MENU_VALUE * s, _dimmed(colour, lit), "center", weight=1.05))
        out.append(_arrow(r.left_x, r.middle, -1, MENU_ARROW * s, accent))
        out.append(_arrow(r.right_x, r.middle, 1, MENU_ARROW * s, accent))
        out.append(hud.text(blurb, cx, r.top + (MENU_VALUE + MENU_BLURB_GAP) * s, MENU_BLURB * s,
                            _dimmed(DIM, 0.6 + 0.4 * lit), "center"))
    for i, sl in enumerate(title_sliders(width, height)):
        out += slider_hud(sl, VOLUMES[i], hangar.volumes[i], muted, hangar.row == VOLUME_ROW + i, s)
    y = height * MENU_PROMPT
    out += [hud.text(START_PROMPT, cx, y, PROMPT * s, CYAN, "center", pulse(now)),
            hud.text(CONTROLS + "     ARROWS CHOOSE", cx, y + MENU_CONTROLS * s, SMALL * s, DIM, "center"),
            hud.text("ECE4701 COMPUTER GRAPHICS", m, height - m - SMALL * s, SMALL * s, DIM, "left", 0.7),
            hud.text(f"FLIGHT {flight.upper()}  (F)", width - m, height - m - SMALL * s, SMALL * s, DIM, "right", 0.7)]
    if best > 0:
        out.append(hud.text(f"BEST {best:,}", cx, m, 18 * s, GOLD, "center"))
    return cat(out)


def _flash(hangar: Hangar, now: float) -> float:
    """1 just after the ship was changed, falling to 0 over HANGAR_FLASH."""
    return max(0.0, 1.0 - (now - hangar.changed) / HANGAR_FLASH)


def hangar_plane(hangar: Hangar, now: float) -> np.ndarray:
    """The chosen ship circling the hole on the title, with a trail of light behind it, so the
    lens bends it too. It circles the way the hole's orbits turn, and fades out as it passes
    nearest the title camera, where it would cross the tagline."""
    style = hangar.chosen_ship
    w = 2.0 * math.pi / HANGAR_PERIOD
    a = w * now
    x, z = HANGAR_ORBIT * math.cos(a), HANGAR_ORBIT * math.sin(a)
    heading = a + math.pi / 2.0                     # prograde: the way gravity.prograde points
    cam = title_view(now).pos
    near = math.atan2(cam.z, cam.x)                 # the orbit's point nearest the camera

    def shown(angle):
        c = np.cos(np.asarray(angle) - near)
        far, close = (math.cos(math.radians(d)) for d in reversed(HANGAR_NEAR))
        k = np.clip((c - far) / (close - far), 0.0, 1.0)
        return 1.0 - k * k * (3.0 - 2.0 * k)

    back = np.linspace(0.0, HANGAR_TRAIL, HANGAR_TRAIL_POINTS)
    angles = a - w * back                           # where the ship was, back along its orbit
    pts = HANGAR_ORBIT * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    pts[0] -= np.array([math.cos(heading), math.sin(heading)]) * HANGAR_SCALE * 0.9   # start at the engines
    f = (1.0 - back[1:] / HANGAR_TRAIL) ** 1.6
    middle = 0.5 * (angles[:-1] + angles[1:])
    rgb = np.asarray(style.trail) * (1.6 * HANGAR_GLOW * f * shown(middle))[:, None]
    trail = scene.ribbon(pts, 0.55 * (0.4 + 0.6 * f), rgb, glow=0.5, glow_r=0.9)   # thinner as it fades
    flash = _flash(hangar, now)
    body = ships.draw(style, x, z, heading, scale=HANGAR_SCALE, thrust=1.0 + 1.5 * flash)
    seen = float(shown(a))
    body[:, 6:9] *= HANGAR_GLOW * (1.0 + 0.8 * flash) * seen
    body[:, 9] *= seen
    return cat_plane([trail, body])


def hangar_inset(hangar: Hangar, now: float, width: int, height: int) -> Inset:
    """The chosen ship big and seen from straight above, on a dark pad beside the menu. It turns
    gently to and fro, and when it has just been chosen it spins in, engines flaring."""
    style = hangar.chosen_ship
    flash = _flash(hangar, now)
    lit = 1.0 if hangar.row == ROW_SHIP else PREVIEW_DIM
    heading = (math.pi / 2.0 + PREVIEW_SWAY * math.sin(2.0 * math.pi * now / PREVIEW_PERIOD)
               + PREVIEW_SPIN * flash * flash)
    pad = scene.one(0.0, 0.0, PREVIEW_PAD, PREVIEW_PAD, 0.0, scene.CIRCLE, (0.0, 0.0, 0.0), PREVIEW_PAD_SHADE)
    rim = scene.one(0.0, 0.0, PREVIEW_PAD, 0.03, 0.0, scene.RING, np.asarray(PREVIEW_RIM) * lit, 0.0, 0.6, 0.2)
    body = ships.draw(style, 0.0, 0.0, heading, thrust=1.0 + 0.08 * math.sin(23.0 * now) + 1.5 * flash)
    engines, hull = body[:len(style.engines)], body[len(style.engines):]     # the engines' glows come first
    engines[:, 6:9] *= PREVIEW_ENGINES
    hull[:, 6:9] *= PREVIEW_HULL
    hull[:, 10] *= PREVIEW_HULL_HALO
    body[:, 6:9] *= lit * (1.0 + 0.8 * flash)
    return Inset(cat_plane([pad, rim, body]), PREVIEW_HALF, preview_box(width, height))


class TitleFall:
    """The title's letters falling into the hole as a run starts. Only a look: the game never
    sees them. Each stroke falls on its own, so the letters come apart on the way in."""

    def __init__(self, world: World, rng: np.random.Generator):
        segs = font.layout(TITLE_TEXT, *TITLE_AT, TITLE_SIZE, "center").astype(float)
        self.mid = (segs[:, 0:2] + segs[:, 2:4]) * 0.5
        self.half = (segs[:, 2:4] - segs[:, 0:2]) * 0.5
        r = gravity.radius(self.mid)
        speed = 0.3 * gravity.circular_speed(r, world.rs, world.gm)    # a little sideways: they spiral in
        self.vel = gravity.prograde(self.mid) * speed[:, None] + rng.normal(0.0, 0.6, self.mid.shape)
        self.alive = np.ones(len(segs), dtype=bool)
        self.age = 0.0

    @property
    def done(self) -> bool:
        return self.age > FALL_TIME or not self.alive.any()

    def update(self, dt: float, world: World) -> None:
        self.age += dt
        idx = np.flatnonzero(self.alive)
        if idx.size == 0:
            return
        t = world.tuning
        pos, vel, swallowed = gravity.move(self.mid[idx], self.vel[idx], np.zeros((idx.size, 2)), dt, world.rs,
                                           world.gm, world.near_radius, t.substeps, world.swallow_radius)
        self.mid[idx], self.vel[idx] = pos, vel
        self.alive[idx[swallowed]] = False

    def rows(self) -> np.ndarray:
        if self.done:
            return scene.rows(0)
        f = max(0.0, min(1.0, (FALL_TIME - self.age) / 1.0))
        m, h = self.mid[self.alive], self.half[self.alive]
        segs = np.concatenate([m - h, m + h], axis=1)
        out = scene.segments(segs, 0.07 * TITLE_SIZE * 1.2, np.array(TITLE_GLOW) * f, opacity=f)
        thin = np.clip(gravity.radius(m) / 15.0, 0.3, 1.0)       # strokes thin out as they near the hole
        out[:, 2] -= out[:, 3] * (1.0 - thin)                    # keep the half length = half segment + radius
        out[:, 3] *= thin
        return out


# ------------------------------------------------------------------ HUD for each state
def _score_block(world: World, shown_score: int, width: int, height: int) -> list[np.ndarray]:
    s = height / 1080.0
    m = MARGIN * s
    out = [hud.text("SCORE", m, m, LABEL * s, DIM),
           hud.text(f"{shown_score:,}", m, m + 26 * s, NUMBER * s, WHITE)]
    t = world.tuning
    mult = world.multiplier
    y = m + (26 + NUMBER + 20) * s
    out.append(hud.text(f"×{mult}", m, y, MULTIPLIER * s, GOLD if mult > 1 else DIM))
    full = mult >= t.max_multiplier
    progress = 1.0 if full else (world.chain % t.chain_per_level) / t.chain_per_level
    x0, yb = m + 52 * s, y + MULTIPLIER * s * 0.5
    out.append(hud.bar(x0, yb, CHAIN_BAR * s, SMALL * s, DIM, 0.35))
    out.append(hud.bar(x0, yb, CHAIN_BAR * s * progress, SMALL * s, GOLD))
    return out


def sector_line(world: World) -> str | None:
    """The HUD's line naming the sector of the wave being fought (or the next one, between waves),
    such as "SECTOR 2   THE DEBRIS BELT", or "ENDLESS   THE PULSAR" after the campaign. None in the
    classic game and the sandbox."""
    t = world.tuning
    if not (t.campaign and t.waves):
        return None
    n = sectors.number_of(world.director.wave)
    return f"{sectors.label(n)}   {sectors.at(n).name}"


def _wave_block(world: World, width: int, height: int) -> list[np.ndarray]:
    s = height / 1080.0
    m = MARGIN * s
    x = width - m
    d = world.director
    if not world.tuning.waves:
        return [hud.text("SANDBOX", x, m, LABEL * s, DIM, "right")]
    out = [hud.text("WAVE", x, m, LABEL * s, DIM, "right"),
           hud.text(str(d.wave), x, m + 26 * s, NUMBER * s, WHITE, "right")]
    y = m + (26 + NUMBER + 20) * s
    if world.game_over:
        pass
    elif d.state == "intermission":
        out.append(hud.text(f"STARTS IN {max(1, math.ceil(d.timer))}", x, y, LABEL * s, CYAN, "right"))
    else:
        left = world.enemies.count() + d.pending
        out.append(hud.text(f"{left} LEFT", x, y, LABEL * s, DIM, "right"))
    line = sector_line(world)
    if line is not None:                  # under the wave's lines, so they sit where the classic game has them
        out.append(hud.text(line, x, y + 26 * s, LABEL * s, WHITE, "right"))
    return out


def _ship_block(world: World, width: int, height: int, now: float) -> list[np.ndarray]:
    s = height / 1080.0
    m = MARGIN * s
    out = []
    y = height - m - 13 * s                                   # the ships left, as icons
    ships = max(world.lives, 0)
    shown = min(ships, SHIPS_SHOWN)
    for i in range(shown):
        out.append(hud.ship_icon(m + 13 * s + i * 32 * s, y, 26 * s, CYAN))
    if ships > shown:              # a long run's ships would reach the level's name: count the rest
        out.append(hud.text(f"+{ships - shown}", m + shown * 32 * s, y - 10 * s, 20 * s, CYAN))
    yh = height - m - 64 * s                                  # the hull, as pips
    out.append(hud.text("HULL", m, yh - LABEL * s * 0.5, LABEL * s, DIM))
    low = world.player_alive and world.hull == 1 and world.max_hull > 1
    colour = RED if low else CYAN
    f = pulse(now, 3.0) if low else 1.0
    x0 = m + 60 * s
    for i in range(world.max_hull):                           # armour (an upgrade) adds a pip
        on = world.player_alive and i < world.hull
        out.append(hud.bar(x0 + i * 32 * s, yh, 20 * s, SMALL * s * 1.4, colour if on else DIM, f if on else 0.3))
    out += weapon_meter(world, width, height)
    return out


def weapon_meter(world: World, width: int, height: int) -> list[np.ndarray]:
    """The second weapon's meter, above the hull's pips: its name, then a pip for each charge it
    holds. A charge ready is lit; a spent one is dim, and the one refilling has a second, lit
    stroke as far as it has come back, less bright than a charge ready.

    It shows two moments, timed on the world's clock: a charge that has just come back
    (World.charged_at) flashes, white and heavy, easing to its gold over METER_FLASH; and after a
    press with none ready (World.empty_at) the empty pips and the name show red, easing back over
    METER_DRY. Both change only the strokes' colour and weight, never how many there are.
    Nothing without a weapon, so the HUD is row for row what it was."""
    if world.weapon is None:
        return []
    s = height / 1080.0
    m = MARGIN * s
    y = height - m - (64 + METER_UP) * s
    back = math.inf if world.charged_at is None else world.time - world.charged_at
    dry = math.inf if world.empty_at is None else world.time - world.empty_at
    flash = max(0.0, 1.0 - back / METER_FLASH) if back >= 0.0 else 0.0
    refused = max(0.0, 1.0 - dry / METER_DRY) if dry >= 0.0 else 0.0
    empty = tuple(c + (r - c) * refused for c, r in zip(DIM, RED))       # DIM itself when nothing was refused
    out = [hud.text(weapons.NAMES[world.weapon], m, y - LABEL * s * 0.5, LABEL * s, empty)]
    part = weapons.filled(world.weapon, world.boons, world.refill)
    for i in range(weapons.most_charges(world.weapon, world.boons)):
        x = m + (METER_PIPS + i * 32) * s
        if i < world.charges:
            newest = flash if i == world.charges - 1 else 0.0
            colour = tuple(c + (w - c) * newest for c, w in zip(METER_COLOUR, WHITE))
            out.append(hud.bar(x, y, 20 * s, SMALL * s * 1.4, colour, weight=1.0 + (METER_FLASH_WEIGHT - 1.0) * newest))
            continue
        out.append(hud.bar(x, y, 20 * s, SMALL * s * 1.4, empty, 0.3 + 0.7 * refused))
        if i == world.charges:
            out.append(hud.bar(x, y, 20 * s * part, SMALL * s * 1.4, METER_COLOUR, METER_FILLING))
    return out


def play_hud(world: World, shown_score: int, flight: str, width: int, height: int, now: float) -> np.ndarray:
    s = height / 1080.0
    out = _score_block(world, shown_score, width, height)
    out += _wave_block(world, width, height)
    out += _ship_block(world, width, height, now)
    level = difficulty.by_key(world.tuning.difficulty)
    y = height - MARGIN * s - SMALL * s
    out.append(hud.text(f"FLIGHT {flight.upper()}", width - MARGIN * s, y, SMALL * s, DIM, "right", 0.7))
    out.append(hud.text(level.name, width - MARGIN * s, y - 26 * s, LABEL * s, LEVEL_COLOUR[level.key], "right", 0.85))
    return cat(out)


def pause_hud(world: World, shown_score: int, flight: str, camera: str, tilt: tuple[float, float],
              width: int, height: int, now: float, ship: str = "",
              volumes: tuple[int, ...] = (VOLUME_STEPS,) * len(VOLUMES), chosen: int = 0,
              muted: bool = False, overlay: bool = False) -> np.ndarray:
    """ship: the name of the ship style flown, shown with the difficulty. volumes: each volume
    slider's notch, in VOLUMES' order; chosen: the slider the keys move, which is lit; muted:
    the game is silent (M, or no sound). overlay: the how-it-works overlay is open, and this
    screen's own text and sliders give way to it: only the play HUD stays."""
    if overlay:
        return play_hud(world, shown_score, flight, width, height, now)
    s = height / 1080.0
    y = height * PAUSE_TOP
    level = difficulty.by_key(world.tuning.difficulty)
    flown = f"{level.name}     {ship}" if ship else level.name
    out = [play_hud(world, shown_score, flight, width, height, now),
           hud.text("PAUSED", width / 2, y, 64 * s, WHITE, "center", weight=1.1),
           hud.text(flown, width / 2, y - 40 * s, LABEL * s, LEVEL_COLOUR[level.key], "center"),
           hud.text(PAUSE_CONTROLS, width / 2, y + 100 * s, 18 * s, CYAN, "center"),
           hud.text(f"FLIGHT {flight.upper()} (F)     CAMERA {camera.upper()} (V)     "
                    f"TILT {tilt[0]:.0f} FAR (PGUP PGDN)  {tilt[1]:.0f} NEAR (HOME END)",
                    width / 2, y + 145 * s, SMALL * s, DIM, "center")]
    for i, sl in enumerate(pause_sliders(width, height)):
        out += slider_hud(sl, VOLUMES[i], volumes[i], muted, i == chosen, s)
    return cat(out)


def wave_reached(world: World) -> int:
    """The last wave fought. Between waves director.wave is already the next one."""
    d = world.director
    return d.wave if d.state == "fighting" else max(1, d.wave - 1)


def restart_lock(world: World) -> float:
    """Seconds of the game-over screen's clock (a lost run: since it ended; a won one: win_since)
    before fire starts a new run, and the screen says so."""
    return WIN_DELAY + WIN_LOCK if world.won else RESTART_LOCK


def win_since(since: float, now: float, messages: Messages) -> float:
    """The win screen's clock: since, the seconds since the run was won, held back while a banner is
    showing or still to come, so that the screen's entrance, at WIN_DELAY, starts only once the
    last banner has gone. The Giant's fall can come just before the win, and its banner must not
    show over the screen. now: the clock time, as the banners count it."""
    return min(since, WIN_DELAY + now - messages.banners_end())


def game_over_hud(world: World, best: int, new_best: bool, since: float, width: int, height: int,
                  now: float) -> np.ndarray:
    """since: seconds since the game ended. A won run (world.won) shows the win screen instead:
    best is then the campaign's on its level, and since the win screen's clock (win_since)."""
    if world.won:
        return win_hud(world, best, new_best, since, width, height, now)
    s = height / 1080.0
    f = max(0.0, min(1.0, (since - GAME_OVER_DELAY) / 0.5))
    if f <= 0.0:
        return hud.empty()
    y = height * 0.3
    level = difficulty.by_key(world.tuning.difficulty)
    out = [hud.text("GAME OVER", width / 2, y, 76 * s, RED, "center", f, weight=1.1),
           hud.text(level.name, width / 2, y - 40 * s, LABEL * s, LEVEL_COLOUR[level.key], "center", f),
           hud.text(f"{world.score:,}", width / 2, y + 120 * s, 44 * s, WHITE, "center", f)]
    if new_best:
        out.append(hud.text("NEW BEST", width / 2, y + 190 * s, 22 * s, GOLD, "center", f * pulse(now)))
    elif best > 0:
        out.append(hud.text(f"BEST {best:,}", width / 2, y + 190 * s, 20 * s, DIM, "center", f))
    reached = wave_reached(world)
    stats = f"WAVE {reached}     KILLS {world.kills}     LURED IN {world.swallowed}"
    if world.tuning.campaign and world.tuning.waves:
        stats = f"{sectors.label(sectors.number_of(reached))}     {stats}"
    out.append(hud.text(stats, width / 2, y + 240 * s, 16 * s, DIM, "center", f))
    if since > RESTART_LOCK:
        out.append(hud.text("CLICK OR PRESS SPACE TO PLAY AGAIN     ESC FOR THE TITLE", width / 2, height * 0.76,
                            20 * s, CYAN, "center", f * pulse(now)))
    return cat(out)


# --- The win screen: a won campaign's game-over screen (game_over_hud, with world.won). A dark plate
# with gold rules, the title, the score, the run's numbers and the ways on, one under the other. Its
# timing is with the other times above (WIN_DELAY and on). Pixels of a 1080-pixel-tall image; the
# heights are tops, measured from the plate's top.
WIN_TITLE_TEXT = "CAMPAIGN CLEAR"
WIN_TOP = 0.165            # the plate's top, as a share of the image's height
WIN_PLATE_W = 1040         # the plate's width, centred...
WIN_PLATE_H = 712          # ...and its height
WIN_PLATE = 0.95           # the plate's strength, as the pick cards' (PICK_PANEL): the disk can sit right behind
                           # the numbers, and they must read
WIN_PLATE_R = 11           # its stroke radius; a stack of them fills it
WIN_RULE_W = 960           # the gold rules' length, centred: one over the title's block and one under the numbers
WIN_RULE = 14              # their weight, as a text size
WIN_RULE_TOP = 40          # the upper rule's height
WIN_LEVEL_FROM = 66        # the level's name
WIN_TITLE_FROM = 100       # the title...
WIN_TITLE = 84             # ...and its cap height: bigger than GAME OVER's
WIN_SUB_FROM = 214         # what was cleared ("ALL FOUR SECTORS CLEARED")...
WIN_SUB = 20               # ...and its cap height
WIN_SCORE_FROM = 270       # the score...
WIN_SCORE = 60             # ...and its cap height
WIN_BEST_FROM = 354        # "NEW CAMPAIGN BEST", or the campaign's best on this level
WIN_BEST = 20
WIN_STATS_FROM = 420       # the run's numbers, side by side: each a number...
WIN_STAT = 30              # ...this tall...
WIN_STAT_LABEL_GAP = 14    # ...with its label this far under it
WIN_STAT_STEP = 250        # from one number's centre to the next
WIN_BOSSES_FROM = 516      # "BOSSES BEATEN" and, under it, their names, each in its colour
WIN_BOSSES = 18            # the names' cap height...
WIN_BOSSES_GAP = 44        # ...and the clear space between two names
WIN_RULE_BOTTOM = 596      # the lower rule's height
WIN_PROMPT_FROM = 624      # play again, or the title
WIN_PROMPT = 20
WIN_ENDLESS_FROM = 666     # where the game goes on
WIN_PULSE_LO = 0.7         # how dim the pulsing lines get. They are dimmed, not faded: a fade thins a stroke's
                           # dark backing (_dimmed), and a faded line sank into the plate
WIN_ENDLESS_TEXT = "FOR A RUN WITH NO END, CHOOSE ENDLESS ON THE TITLE"
WIN_RISE = 14              # how far a line climbs as it comes in


def bosses_beaten(world: World) -> list[int]:
    """The bosses a won run beat, in order: the boss of each sector from the one it started at to
    the campaign's last. A sector with a boss is cleared only by beating it, so this needs no count."""
    first = max(1, int(world.tuning.start_sector))
    return [sectors.at(n).boss for n in range(first, len(sectors.SECTORS) + 1) if sectors.at(n).boss is not None]


def win_cleared_line(world: World) -> str:
    """The win screen's line under its title: the sectors the run cleared."""
    first, last = max(1, int(world.tuning.start_sector)), len(sectors.SECTORS)
    if first <= 1:
        return "ALL FOUR SECTORS CLEARED"
    return f"SECTOR {last} CLEARED" if first >= last else f"SECTORS {first} TO {last} CLEARED"


def _win_plate(left: float, top: float, right: float, bottom: float, s: float, fade: float) -> np.ndarray:
    """A dark plate: black strokes only darken what is behind them (hud.frag), so the words stay
    bright over the disk."""
    rad = WIN_PLATE_R * s
    ys = np.arange(top + rad, bottom - rad + 0.5, rad * 0.5)       # close enough that the ends make a straight edge
    segs = np.stack([np.full_like(ys, left + rad), ys, np.full_like(ys, right - rad), ys], axis=1)
    return hud.strokes(segs, float(rad), (0.0, 0.0, 0.0), fade * WIN_PLATE, glow_radius=0.0, glow=0.0, shadow=0.0)


def win_hud(world: World, best: int, new_best: bool, since: float, width: int, height: int, now: float) -> np.ndarray:
    """The win screen. since: its clock (win_since); nothing is drawn before WIN_DELAY, then its
    lines come in from the top down, and from restart_lock on it says how to go on. best: the
    campaign's best score on this level; new_best: this run set it."""
    t = since - WIN_DELAY
    if t <= 0.0:
        return hud.empty()
    s = height / 1080.0
    cx = width / 2.0
    top = height * WIN_TOP
    level = difficulty.by_key(world.tuning.difficulty)
    out = []

    def line(order: int, parts: list[np.ndarray]) -> None:
        """Bring these rows in as the order-th line: each line fades in and climbs into place."""
        f = _ramp(t, order * WIN_STAGGER, WIN_IN)
        for rows in parts:
            if f > 0.0 and len(rows):
                rows = _shift(rows.copy(), (1.0 - f) * WIN_RISE * s)
                rows[:, 11] *= f
                out.append(rows)

    def rule(y: float) -> np.ndarray:
        return hud.bar(cx - WIN_RULE_W * s / 2.0, top + y * s, WIN_RULE_W * s, WIN_RULE * s, GOLD)

    plate_f = _ramp(t, 0.0, WIN_IN)
    throb = WIN_PULSE_LO + (1.0 - WIN_PULSE_LO) * (pulse(now) - 0.55) / 0.45       # pulse runs from 0.55 to 1
    out.append(_win_plate(cx - WIN_PLATE_W * s / 2.0, top, cx + WIN_PLATE_W * s / 2.0, top + WIN_PLATE_H * s, s, plate_f))
    line(0, [rule(WIN_RULE_TOP),
             hud.text(level.name, cx, top + WIN_LEVEL_FROM * s, LABEL * s, LEVEL_COLOUR[level.key], "center"),
             hud.text(WIN_TITLE_TEXT, cx, top + WIN_TITLE_FROM * s, WIN_TITLE * s, GOLD, "center", weight=1.1)])
    line(1, [hud.text(win_cleared_line(world), cx, top + WIN_SUB_FROM * s, WIN_SUB * s, WHITE, "center")])
    line(2, [hud.text(f"{world.score:,}", cx, top + WIN_SCORE_FROM * s, WIN_SCORE * s, WHITE, "center", weight=1.05)])
    if new_best:
        line(3, [hud.text("NEW CAMPAIGN BEST", cx, top + WIN_BEST_FROM * s, WIN_BEST * s, _dimmed(GOLD, throb),
                          "center")])
    elif best > 0:
        line(3, [hud.text(f"CAMPAIGN BEST {best:,}", cx, top + WIN_BEST_FROM * s, WIN_BEST * s, DIM, "center")])
    beaten = bosses_beaten(world)
    cleared = len(sectors.SECTORS) - max(1, int(world.tuning.start_sector)) + 1
    stats = (("SECTORS", f"{cleared}"), ("KILLS", f"{world.kills:,}"), ("LURED IN", f"{world.swallowed:,}"))
    parts = []
    for i, (label, number) in enumerate(stats):
        x = cx + (i - (len(stats) - 1) / 2.0) * WIN_STAT_STEP * s
        y = top + WIN_STATS_FROM * s
        parts += [hud.text(number, x, y, WIN_STAT * s, WHITE, "center"),
                  hud.text(label, x, y + (WIN_STAT + WIN_STAT_LABEL_GAP) * s, LABEL * s, DIM, "center")]
    line(4, parts)
    if beaten:
        names = [f"THE {ENEMY_NAMES[kind].upper()}" for kind in beaten]
        size, gap = WIN_BOSSES * s, WIN_BOSSES_GAP * s
        widths = [font.measure(name, size) for name in names]
        x = cx - (sum(widths) + gap * (len(names) - 1)) / 2.0
        y = top + WIN_BOSSES_FROM * s
        parts = [hud.text("BOSSES BEATEN", cx, y, LABEL * s, DIM, "center")]
        for kind, name, w in zip(beaten, names, widths):
            parts.append(hud.text(name, x, y + (LABEL + WIN_STAT_LABEL_GAP) * s, size, KIND_COLOUR[kind], "left"))
            x += w + gap
        line(5, parts)
    line(6, [rule(WIN_RULE_BOTTOM),
             hud.text(WIN_ENDLESS_TEXT, cx, top + WIN_ENDLESS_FROM * s, LABEL * s, DIM, "center")])
    if since > restart_lock(world):
        f = _ramp(since, restart_lock(world), WIN_IN)
        out.append(hud.text("CLICK OR PRESS SPACE TO PLAY AGAIN     ESC FOR THE TITLE", cx, top + WIN_PROMPT_FROM * s,
                            WIN_PROMPT * s, _dimmed(CYAN, throb), "center", f))
    return cat(out)


# --- The pick screen: between sectors, one card per upgrade on offer (world.offers), drawn over
# the play HUD while the world waits. Every number that sets its look or its layout is here.
# Sizes are for a 1080-pixel-tall image, then scaled by s = height / 1080.
# The middle band starts under the clear-banner, at 0.2 * height + PICK_BELOW_BANNER * s, and ends
# above the tips, at height - PICK_ABOVE_TIPS * s. Nothing this screen draws leaves that band.
PICK_DELAY = 1.2           # seconds from the offers appearing (a sector's clear) to the screen: the last explosion first

PICK_BELOW_BANNER = 110    # the band's top, this far under 0.2 of the height, clear of "SECTOR N CLEAR"
PICK_ABOVE_TIPS = 120      # the band's bottom, this far above the image's bottom, clear of the tips

PICK_HEADING = "CHOOSE AN UPGRADE"
PICK_WEAPON_HEADING = "CHOOSE A SECOND WEAPON"      # over the weapon cards (upgrades.WEAPONS)
PICK_HEAD = 32             # the heading's cap height
PICK_HEAD_FROM = 48        # the heading's top, below the band's top
PICK_SUB = 18              # the next sector, under the heading ("SECTOR 2   THE DEBRIS BELT")
PICK_SUB_GAP = 18          # from the heading's cap to that line, clear of the heading's glow
PICK_LASTS_TEXT = "IT LASTS THE RUN"
PICK_LASTS = 15            # that line, under the sector
PICK_LASTS_GAP = 14        # from the sector line's cap to it
PICK_CARD_FROM = 172       # the cards' top, below the band's top (under "IT LASTS THE RUN")
PICK_CARD_W = 448          # one card's width; one to three of them, centred as a row
PICK_CARD_H = 252          # and its height
PICK_GAP = 32              # clear space between neighbours
PICK_TAKEN = 14            # "TAKEN   TWIN GUNS   ...", under the cards; nothing when none are taken
PICK_TAKEN_GAP = 36        # from the cards' bottom to that line (the entrance climbs inside this)
PICK_CONTROLS = 16         # the keys, the mouse and the gamepad, one line
PICK_CONTROLS_GAP = 28     # from the taken line's cap to it, so the two lines don't meet
PICK_HINT = "{keys} OR CLICK     ARROWS AND ENTER     PAD AND FIRE"   # {keys}: a number key for each card on offer

PICK_PAD = 28              # the name and the blurb stay this far inside a card, either side
PICK_NUM = 18              # the key, 1 to 3, centred over the drawing
PICK_NUM_FROM = 16         # its top, from the card's top
PICK_ICON_FROM = 94        # the drawing's centre, from the card's top
PICK_ICON_BOX = 38         # half the drawing's width and height
PICK_ICON_STROKE = 24      # its line weight, as a text size: thick enough to read at 1280x720
PICK_ICON_WEIGHT = 1.55
PICK_NAME = 22             # the upgrade's name
PICK_NAME_FROM = 156       # its top, from the card's top
PICK_BLURB = 15            # what it does
PICK_BLURB_FROM = 198      # its top, from the card's top
PICK_CAPTION_PAD = 36      # the heading's plate extends this far past the heading, either side
PICK_CAPTION_ABOVE = 16    # and this far above the heading's top
PICK_CAPTION_BELOW = 12    # and this far below "IT LASTS THE RUN"'s cap

PICK_PANEL = 0.95          # the dark plate's strength. The disk behind a card is bright enough that a light
                           # shade leaves the words unreadable; this takes it down near the shadow floor
PICK_PANEL_R = 11          # the plate's stroke radius; a stack of them fills a rounded rectangle
PICK_CORNER = 22           # how round those corners are
PICK_FRAME = 15            # the frame's line weight, as a text size
PICK_FRAME_IN = 8          # the frame sits this far inside the card, so its stroke stays inside
PICK_CHAMFER = 16          # the frame's corner cut
PICK_TICK = 13             # the chosen card's corner ticks
PICK_TICK_ARM = 20         # how long each arm of a tick is
PICK_TICK_IN = 16          # the ticks sit this far inside the card

PICK_ENTER = 0.35          # seconds from the screen opening: the entrance is over, and nothing moves after
PICK_STAGGER = 0.0625      # each card starts this long after the one on its left (1/16 s)
PICK_CARD_IN = 0.1875      # how long one card takes to fade and rise (3/16 s); the last is in before PICK_ENTER
PICK_CHROME_IN = 0.25      # the heading, the taken line and the controls fade in, without moving
PICK_RISE = 20             # how far a card climbs, in the gap under the cards
PICK_PULSE = 1.15          # the chosen card's throb (pulse's rate): the only motion once the entrance is over
PICK_PULSE_LO = 0.84       # its dimmest, still brighter than a card that isn't chosen (MENU_UNCHOSEN)

# One line drawing per card, in a box from -1 to 1, y down. Keyed by the card's key.
_RING = ((-0.48, 0.0), (-0.394, -0.32), (-0.16, -0.554), (0.16, -0.64), (0.48, -0.554), (0.714, -0.32),
         (0.8, 0.0), (0.714, 0.32), (0.48, 0.554), (0.16, 0.64), (-0.16, 0.554), (-0.394, 0.32), (-0.48, 0.0))
PICK_ICONS: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {
    "twin": (          # two shots side by side
        ((-0.40, 0.82), (-0.40, -0.28)),
        ((-0.62, -0.02), (-0.40, -0.78), (-0.18, -0.02)),
        ((0.40, 0.82), (0.40, -0.28)),
        ((0.18, -0.02), (0.40, -0.78), (0.62, -0.02)),
    ),
    "rapid": (         # a row of chevrons, the way the shots come
        ((-0.64, -0.22), (0.0, -0.58), (0.64, -0.22)),
        ((-0.64, 0.28), (0.0, -0.08), (0.64, 0.28)),
        ((-0.64, 0.78), (0.0, 0.42), (0.64, 0.78)),
    ),
    "heavy": (         # a shot flying right, its head striking a ring
        ((-1.0, 0.0), (-0.62, 0.0)),
        ((-0.86, -0.36), (-0.50, 0.0), (-0.86, 0.36)),
        _RING,
    ),
    "long": (          # a long dashed shot
        ((-1.0, 0.0), (-0.62, 0.0)),
        ((-0.40, 0.0), (-0.02, 0.0)),
        ((0.16, 0.0), (0.42, 0.0)),
        ((0.50, -0.30), (0.98, 0.0), (0.50, 0.30)),
    ),
    "armour": (        # a shield, and one more hull pip over it
        ((-0.28, -0.86), (0.28, -0.86)),
        ((-0.62, -0.42), (0.62, -0.42), (0.78, -0.02), (0.38, 0.50), (0.0, 0.92),
         (-0.38, 0.50), (-0.78, -0.02), (-0.62, -0.42)),
        ((-0.30, 0.02), (0.0, 0.52), (0.30, 0.02)),
    ),
    "afterburner": (   # the engine, and the flame behind it
        ((-0.40, -0.78), (0.40, -0.78)),
        ((-0.22, -0.78), (-0.22, -0.52)),
        ((0.22, -0.78), (0.22, -0.52)),
        ((-0.26, -0.38), (0.0, 0.02), (0.26, -0.38)),
        ((-0.48, -0.02), (0.0, 0.48), (0.48, -0.02)),
        ((-0.72, 0.28), (0.0, 0.94), (0.72, 0.28)),
    ),
}


# The second weapons' cards and their improvements' (phase 4). Each weapon has a drawing of its own,
# and each of its improvements shows that drawing small with a gold mark for what it adds
# (PICK_MARKS), so an improvement reads as its weapon's at a glance.
_Chain = tuple[tuple[float, float], ...]
ICON_SMALL = (0.62, -0.3, -0.24)      # a weapon's drawing on its improvements' cards: its scale, and where its middle goes
ICON_DISC = (0.12, -0.06, 0.3)        # the lance's dark disc: its centre and radius
ICON_BEND = (0.58, 205.0, 335.0)      # its light's bend round the disc: the radius, and the angles (degrees, y down)
                                      # it comes on and leaves at, going over the top
ICON_HOT = 0.8                        # the hot lance's second line bends at this radius


def _arc(radius: float, start: float, end: float, steps: int, cx: float = 0.0, cy: float = 0.0) -> _Chain:
    """Points round a circle from one angle to the other (degrees; y down, so 270 is the top)."""
    angles = [math.radians(start + (end - start) * k / steps) for k in range(steps + 1)]
    return tuple((cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles)


def _bend(radius: float) -> _Chain:
    """The lance's light: straight in from the lower left, round over the top of the dark disc at
    this radius, and straight out to the lower right. The straight parts leave the bend along its
    tangent and stop at the box's edge."""
    cx, cy, _ = ICON_DISC
    _, on, off = ICON_BEND
    over = _arc(radius, on, off, 8, cx, cy)
    ends = []
    for (x, y), angle, way in ((over[0], on, -1.0), (over[-1], off, 1.0)):
        tx, ty = -way * math.sin(math.radians(angle)), way * math.cos(math.radians(angle))
        reach = min((0.94 - way * x) / abs(tx), (0.94 - y) / abs(ty))      # to the side's edge or the bottom's
        ends.append((x + tx * reach, y + ty * reach))
    return (ends[0],) + over + (ends[1],)


def _small(chains: tuple[_Chain, ...]) -> tuple[_Chain, ...]:
    """A weapon's drawing at ICON_SMALL, up and to the left, leaving the lower right for a mark."""
    k, dx, dy = ICON_SMALL
    return tuple(tuple((dx + k * x, dy + k * y) for x, y in chain) for chain in chains)


_SHIP = tuple((0.26 * float(x), 0.26 * float(y)) for x, y in hud.SHIP_ICON)        # the ship, nose up
_PULSE = (_SHIP, _arc(0.54, 0.0, 360.0, 16)) + tuple(_arc(0.93, a - 27.0, a + 27.0, 4) for a in (0.0, 90.0, 180.0, 270.0))
_LANCE = (_arc(ICON_DISC[2], 0.0, 360.0, 12, ICON_DISC[0], ICON_DISC[1]), _bend(ICON_BEND[0]))
_CELL = (((0.36, 0.5), (0.9, 0.5)), ((0.63, 0.23), (0.63, 0.77)))                             # a plus: one more
_COILS = (((0.34, 0.2), (0.6, 0.5), (0.34, 0.8)), ((0.66, 0.2), (0.92, 0.5), (0.66, 0.8)))       # two chevrons: sooner
PICK_ICONS.update({
    "pulse": _PULSE,                               # the ship, its ring, and the burst going out
    "lance": _LANCE,                               # the dark disc, and light bending round it
    "pulse_charge": _small(_PULSE),
    "lance_charge": _small(_LANCE),
    "pulse_quick": _small(_PULSE),
    "lance_quick": _small(_LANCE),
    "pulse_reach": (_SHIP,) + tuple(_arc(0.5, a - 27.0, a + 27.0, 4) for a in (45.0, 135.0, 225.0, 315.0)),   # the old ring, broken
    "lance_power": _LANCE,
})
# The gold marks drawn over a card's drawing: what an improvement adds to its weapon.
PICK_MARKS: dict[str, tuple[_Chain, ...]] = {
    "pulse_charge": _CELL,                         # one more charge
    "lance_charge": _CELL,
    "pulse_quick": _COILS,                         # a charge sooner
    "lance_quick": _COILS,
    "pulse_reach": (_arc(0.93, 0.0, 360.0, 20),),  # the wider ring, whole
    "lance_power": (_bend(ICON_HOT),),             # a second, hotter line outside the first
}


def pick_heading(world: World) -> str:
    """The pick screen's heading: "CHOOSE A SECOND WEAPON" over the weapon cards (a run's first pick
    without a weapon), "CHOOSE AN UPGRADE" over any others."""
    weapons_up = bool(world.offers) and all(key in upgrades.WEAPONS for key in world.offers)
    return PICK_WEAPON_HEADING if weapons_up else PICK_HEADING


def pick_lines(world: World) -> tuple[str, str]:
    """The heading and what comes next, such as ("CHOOSE AN UPGRADE", "SECTOR 2   THE DEBRIS BELT").
    The second line is empty in the classic game and the sandbox, which never open this screen."""
    return pick_heading(world), sector_line(world) or ""


def pick_taken_line(world: World) -> str:
    """The cards already taken this run, such as "TAKEN   SHOVE PULSE   RAPID FIRE", or "" when none."""
    if not world.taken:
        return ""
    names = [upgrades.CARD[key].name for key in world.taken]
    return "TAKEN   " + "   ".join(names)


def pick_hint(count: int) -> str:
    """The pick screen's controls line, naming a number key for each of the count cards on offer:
    "1 2 OR CLICK ..." over the two weapon cards, "1 2 3 OR CLICK ..." over three upgrades."""
    return PICK_HINT.format(keys=" ".join(str(i + 1) for i in range(count)))


def pick_cards(n: int, width: int, height: int) -> list[tuple[float, float, float, float]]:
    """The pick screen's n cards, left to right: (left, top, right, bottom) in image pixels.
    The hit test and the drawing both use this, and no other place decides where a card sits."""
    if n <= 0:
        return []
    s = height / 1080.0
    w, h, gap = PICK_CARD_W * s, PICK_CARD_H * s, PICK_GAP * s
    top = 0.2 * height + PICK_BELOW_BANNER * s + PICK_CARD_FROM * s
    left0 = (width - (n * w + (n - 1) * gap)) / 2.0
    return [(left0 + i * (w + gap), top, left0 + i * (w + gap) + w, top + h) for i in range(n)]


def pick_hit(n: int, px: float, py: float, width: int, height: int) -> int | None:
    """The card under image pixel (px, py) when n are shown, or None. The edges count."""
    for i, (left, top, right, bottom) in enumerate(pick_cards(n, width, height)):
        if left <= px <= right and top <= py <= bottom:
            return i
    return None


def _ramp(now: float, start: float, length: float) -> float:
    """0 at start and 1 from start + length on, easing in between. No motion after it arrives."""
    u = (now - start) / length if length > 0.0 else 1.0
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _card_motion(now: float, since: float, index: int, s: float) -> tuple[float, float]:
    """One card's entrance: how fully it is in, and how far (px) it still sits below its place."""
    arrived = _ramp(now, since + index * PICK_STAGGER, PICK_CARD_IN)
    return arrived, (1.0 - arrived) * PICK_RISE * s


def _chosen_bright(now: float, on: bool) -> float:
    """How bright a card's colour is. The one chosen throbs, and stays brighter than the others,
    which are held at MENU_UNCHOSEN (a fade would thin the dark backing; _dimmed's note)."""
    if not on:
        return MENU_UNCHOSEN
    t = (pulse(now, PICK_PULSE) - 0.55) / 0.45       # pulse runs from 0.55 to 1
    return PICK_PULSE_LO + (1.0 - PICK_PULSE_LO) * t


def _tone(colour, now: float, on: bool):
    return _dimmed(colour, _chosen_bright(now, on))


def _shift(rows: np.ndarray, dy: float) -> np.ndarray:
    """The same rows, dy pixels down the image. dy of 0 leaves the array alone."""
    if dy == 0.0 or len(rows) == 0:
        return rows
    out = rows.copy()
    out[:, 1] += dy
    out[:, 3] += dy
    return out


def _plate(left: float, top: float, right: float, bottom: float, s: float, fade: float) -> np.ndarray:
    """A rounded dark plate that stays inside the card. Black strokes only darken (hud.frag draws
    every stroke twice: MIN darkens, then MAX adds the light, and black has none), so the frame
    and the words stay bright over a disk that happens to sit behind the cards."""
    rad = PICK_PANEL_R * s
    pad = rad + 1.0                               # the capsule's edge stays 1 px inside the card
    y0, y1 = top + pad, bottom - pad
    if y1 <= y0 + 1.0:
        return hud.empty()
    step = max(rad * 1.2, 2.0)                    # each stroke covers ±rad, so this overlaps solidly
    ys = np.arange(y0, y1 + step * 0.25, step, dtype=np.float64)
    ys = ys[ys <= y1]
    if len(ys) == 0:
        return hud.empty()
    corner = PICK_CORNER * s
    dy = np.minimum(ys - y0, y1 - ys)
    span = np.clip(corner - dy, 0.0, None)
    cut = np.where(dy < corner, corner - np.sqrt(np.maximum(corner * corner - span * span, 0.0)), 0.0)
    x0 = left + pad + cut
    x1 = right - pad - cut
    keep = x1 > x0 + 1.0
    if not np.any(keep):
        return hud.empty()
    segs = np.stack([x0[keep], ys[keep], x1[keep], ys[keep]], axis=1)
    return hud.strokes(segs, float(rad), (0.0, 0.0, 0.0), fade * PICK_PANEL, glow_radius=0.0, glow=0.0, shadow=0.0)


def _frame(left: float, top: float, right: float, bottom: float, s: float, colour, fade: float,
           on: bool) -> np.ndarray:
    m, c = PICK_FRAME_IN * s, PICK_CHAMFER * s
    left, top, right, bottom = left + m, top + m, right - m, bottom - m
    pts = [(left + c, top), (right - c, top), (right, top + c), (right, bottom - c),
           (right - c, bottom), (left + c, bottom), (left, bottom - c), (left, top + c), (left + c, top)]
    return hud.polyline(pts, PICK_FRAME * s, colour, fade, weight=1.6 if on else 1.15)


def _ticks(left: float, top: float, right: float, bottom: float, s: float, colour, fade: float) -> np.ndarray:
    """Four corner ticks, only on the chosen card, so it stands out before the pulse is read."""
    m, arm = PICK_TICK_IN * s, PICK_TICK_ARM * s
    left, top, right, bottom = left + m, top + m, right - m, bottom - m
    chains = (((left, top + arm), (left, top), (left + arm, top)),
              ((right - arm, top), (right, top), (right, top + arm)),
              ((right, bottom - arm), (right, bottom), (right - arm, bottom)),
              ((left + arm, bottom), (left, bottom), (left, bottom - arm)))
    return cat([hud.polyline(chain, PICK_TICK * s, colour, fade, weight=1.3) for chain in chains])


def _icon(key: str, cx: float, cy: float, box: float, s: float, colour, fade: float, mark=None) -> np.ndarray:
    """A card's drawing in colour, and over it its mark (PICK_MARKS), if it has one, in mark."""
    size = PICK_ICON_STROKE * s
    parts = []
    for chains, tone in ((PICK_ICONS[key], colour), (PICK_MARKS.get(key, ()), mark if mark is not None else colour)):
        for chain in chains:
            pts = [(cx + x * box, cy + y * box) for x, y in chain]
            parts.append(hud.polyline(pts, size, tone, fade, weight=PICK_ICON_WEIGHT))
    return cat(parts)


def pick_card_rows(key: str, index: int, chosen: int, rect: tuple[float, float, float, float],
                   height: int, now: float, since: float) -> np.ndarray:
    """One card's rows. Once the entrance is over (now >= since + PICK_ENTER) they lie inside rect;
    until then the card is still rising into that place. chosen is the card the keys are on."""
    s = height / 1080.0
    left, top, right, bottom = rect
    on = index == chosen
    fade, dy = _card_motion(now, since, index, s)
    upgrade = upgrades.CARD[key]
    cx = (left + right) / 2.0
    gold, white, cyan = _tone(GOLD, now, on), _tone(WHITE, now, on), _tone(CYAN, now, on)
    parts = [_plate(left, top, right, bottom, s, fade),
             _frame(left, top, right, bottom, s, gold, fade, on),
             _icon(key, cx, top + PICK_ICON_FROM * s, PICK_ICON_BOX * s, s, cyan, fade, gold),
             hud.text(str(index + 1), cx, top + PICK_NUM_FROM * s, PICK_NUM * s, gold, "center", fade),
             hud.text(upgrade.name, cx, top + PICK_NAME_FROM * s, PICK_NAME * s, white, "center", fade, weight=1.05),
             hud.text(upgrade.blurb, cx, top + PICK_BLURB_FROM * s, PICK_BLURB * s, cyan, "center", fade)]
    if on:
        parts.append(_ticks(left, top, right, bottom, s, gold, fade))
    return _shift(cat(parts), dy)


def pick_hud(world: World, chosen: int, width: int, height: int, now: float, since: float) -> np.ndarray:
    """The pick screen's rows, drawn over the play HUD while world.offers waits for the pick.
    chosen: the card the keys and the mouse are on (its place in world.offers); since: the clock
    time the screen opened. now keeps running while the world is frozen, and drives the entrance
    and the chosen card's pulse. No offers: nothing to draw."""
    offers = tuple(world.offers)
    if not offers:
        return hud.empty()
    s = height / 1080.0
    band_top = 0.2 * height + PICK_BELOW_BANNER * s
    fade = _ramp(now, since, PICK_CHROME_IN)
    head, nxt = pick_lines(world)
    cx = width / 2.0
    head_y = band_top + PICK_HEAD_FROM * s
    cap_half = font.measure(head, PICK_HEAD * s) / 2.0 + PICK_CAPTION_PAD * s
    lasts_y = head_y + (PICK_HEAD + PICK_SUB_GAP + PICK_SUB + PICK_LASTS_GAP) * s
    out = [_plate(cx - cap_half, head_y - PICK_CAPTION_ABOVE * s, cx + cap_half,
                  lasts_y + (PICK_LASTS + PICK_CAPTION_BELOW) * s, s, fade),
           hud.text(head, cx, head_y, PICK_HEAD * s, GOLD, "center", fade, weight=1.1),
           hud.text(nxt, cx, head_y + (PICK_HEAD + PICK_SUB_GAP) * s, PICK_SUB * s, WHITE, "center", fade),
           hud.text(PICK_LASTS_TEXT, cx, lasts_y, PICK_LASTS * s, CYAN, "center", fade)]
    cards = pick_cards(len(offers), width, height)
    for i, key in enumerate(offers):
        out.append(pick_card_rows(key, i, chosen, cards[i], height, now, since))
    taken_y = cards[0][3] + PICK_TAKEN_GAP * s
    taken = pick_taken_line(world)
    if taken:
        out.append(hud.text(taken, cx, taken_y, PICK_TAKEN * s, CYAN, "center", fade))
    controls_y = taken_y + (PICK_TAKEN + PICK_CONTROLS_GAP) * s
    out.append(hud.text(pick_hint(len(offers)), cx, controls_y, PICK_CONTROLS * s, CYAN, "center", fade))
    return cat(out)
