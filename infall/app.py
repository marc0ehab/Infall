"""The game: fly around the hole, shoot the waves of enemies, lure them in.

The game moves between four states: the title, playing, paused and game over (screens.py
draws each one). The loop runs the simulation at a fixed 120 steps a second while playing
(and after game over, so the last explosion plays out), and draws as often as the screen
allows, blending positions between the last two steps. Input is read once a frame and turned
into Actions for the steps of that frame.

Grey-box keys are for judging the feel and are listed in HELP (printed at start, and by F1).

The how-it-works overlay (overlay.py) opens over the pause screen, with I, Tab or the gamepad's
Back. While it is open the world doesn't step, the pause screen's own keys and sliders rest, and
every way out of it puts the grey-box switches back as they were when it opened.
"""
from __future__ import annotations

import dataclasses
import math
import pathlib
import time

import glfw
import numpy as np

from . import overlay, screens, settings
from .input.bindings import to_actions
from .input.devices import Devices
from .render import scene
from .render.blackhole import Renderer
from .render.camera import CHASE, NORTH, CameraRig, blend, pick, pixel_to_ndc
from .render.fx import Fx
from .render.moments import Moments
from .screens import GAME_OVER, PAUSED, PLAYING, TITLE
from .sim import beam, difficulty, sectors, weapons
from .sim.kinds import BRUTE, DART, DRONE, GIANT, GUNNER, ORBITER, SHADE
from .sim.tuning import DT, FLIGHT_MODELS, Tuning
from .sim.world import World

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "scratch" / "greybox"
MAX_STEPS_PER_FRAME = 8        # past this the game slows down instead of freezing to catch up
SANDBOX_KEYS = {glfw.KEY_1: DRONE, glfw.KEY_2: DART, glfw.KEY_3: GUNNER, glfw.KEY_4: BRUTE, glfw.KEY_5: ORBITER,
                glfw.KEY_6: GIANT, glfw.KEY_7: SHADE}
WEAPON_KEYS = {glfw.KEY_8: weapons.PULSE, glfw.KEY_9: weapons.LANCE}     # the sandbox: arm the ship with one
PICK_KEYS = {glfw.KEY_1: 0, glfw.KEY_2: 1, glfw.KEY_3: 2}     # the pick screen's cards, while it is up
OVERLAY_KEYS = (glfw.KEY_I, glfw.KEY_TAB)    # open the how-it-works overlay, and close it again (so does Esc)
PICK_LOCK = 0.5                # s after the pick screen opens before Space, a click, RT or Start take a card:
                               # a shot fired as it opens isn't a pick. Keys 1-3 and Enter, never pressed in play, aren't held back
SCORE_ROLL = 8.0               # how fast the shown score catches up with the real one (per second)
SAVE_AFTER = 1.0               # seconds the settings sit still, off a run, before they're written

HELP = """\
Infall
  start     click, Space or Enter (gamepad: Start)    Esc  pause; on the title, quit
  title     up/down (W/S, d-pad) pick mode, difficulty, ship, music or effects; left/right (A/D) change it, or click the arrows
  mode      CAMPAIGN: four sectors, won when the Giant is beaten. ENDLESS: the sectors come round until the last ship is lost
  move      WASD or arrows, left stick          boost   Shift, left trigger or LB
  aim       mouse (through the lens), right stick
  fire      left mouse button or Space, right trigger, or push the right stick
  weapon    the second weapon, once a card gives one: E, right mouse button or RB. A press spends one charge
  paused    Esc or P to go on, Q to quit to the title
  overlay   I, Tab or gamepad Back, in play or paused: how it works, a page a technique, with markers on the
            frozen frame. Left/right turn the pages; Space, Enter or gamepad A show me (a grey-box switch);
            I, Tab, Back or Esc close it, the game still paused
  upgrade   between sectors: 1 2 3 or click a card; left/right, then Enter or Space (gamepad: d-pad, then RT or Start)
  volume    music and effects: the title's last two rows; paused, up/down picks one and left/right moves it.
            Click their arrows or drag them
  saved     the mode, difficulty, ship and both volumes, in settings.json (delete it to start afresh)
  M         sound on/off (not saved)
Grey-box keys
  F         flight model: orbital / arcade / newtonian
  V         camera: north-up / chase              R  guide rings (swallow, 2 r_s, 3 r_s, wall)
  G         grid on/off                           N  waves on/off (off = sandbox)   K  remove all enemies
            (in the sandbox, K puts out the pulsar's beam too)
  1 to 7    sandbox: bring in a drone, dart, gunner, brute, the Orbiter, the Giant or the Shade (the
            bosses). 7 also lights the pulsar's beam if it is out: only its sweeps strip the Shade's shield
  8 9       sandbox: arm the ship with the shove pulse or the light lance, its charges full
  [ ]       sandbox: hole smaller / bigger (r_s)  T  slow motion
  PgUp/PgDn camera tilt far from the hole         Home/End  camera tilt near the hole
  scroll    camera distance                        H  half-res black hole   B  bloom
  C         debug colours (which image you see)   F12  screenshot      F1  this help
"""


def run_tuning(hangar: screens.Hangar, base: Tuning) -> Tuning:
    """The Tuning a run started from the title plays: a copy of base (the game's, with its live
    changes) set for the hangar's difficulty and mode."""
    tuning = difficulty.tuning_for(hangar.chosen_level, base)
    tuning.endless = hangar.chosen_mode.endless
    return tuning


def best_key(tuning: Tuning) -> tuple[str, str]:
    """Where a run with this Tuning keeps its best score: its mode's key and its difficulty's."""
    return screens.mode_of(tuning).key, tuning.difficulty


def record_best(best: dict[tuple[str, str], int], world: World) -> bool:
    """A run is over: keep its score if it is the best for its mode and difficulty (best_key).
    True if it is a new best. A run started at a later sector sets none, nor one started with a
    weapon or with a rule's switch on (sectors.counts_for_best)."""
    if not sectors.counts_for_best(world.tuning):
        return False
    key = best_key(world.tuning)
    new = world.score > best.get(key, 0)
    best[key] = max(best.get(key, 0), world.score)
    return new


class Game:
    overlay: overlay.Overlay | None = None   # the how-it-works overlay while it is open. Defaults here, on the
    back_was = False                         # class, so a Game made without __init__ (the tests' bare games)
    confirm_was = False                      # has them too
    pad_last = False                         # the last frame's input came from the gamepad (the overlay's keys line)

    def __init__(self, window, width: int, height: int, plane_size: int = 4096, seed: int = 1,
                 start_state: str = TITLE, sound=None, *, settings_path: pathlib.Path | None = None,
                 start_sector: int = 1, weapon: str | None = None, tear: bool = False, heat: bool = False,
                 start_at_boss: bool = False):
        """settings_path: where the title's choices are kept between games (settings.py). Only the
        real game passes one; with None (the tools and tests) nothing is read or written.
        start_sector: every run starts at this sector (python -m infall --sector N); such runs
        set no best score. start_at_boss: and at its last wave, its boss's (--boss); nor do
        these. weapon: every run starts with this second weapon (weapons.KEYS;
        --weapon); such runs set none either. tear, heat: every run has that rule's switch on
        (Tuning.tear, Tuning.heat; --tear, --heat), which acts in the campaign only; such runs set
        none either."""
        self.window = window
        self.sound = sound                       # audio.Cues, or None for no sound at all
        self.tuning = Tuning(start_sector=start_sector, weapon=weapon,   # one Tuning for every run, so live changes stay
                             tear=tear, heat=heat, start_at_boss=start_at_boss)
        self.seed = seed
        self.runs = 0
        self.world = World(seed=seed, tuning=self.tuning) if start_state == PLAYING else self.title_world()
        self.rig = CameraRig()
        self.renderer = Renderer(width, height, plane_size=plane_size)
        self.devices = Devices(window)
        self.title_view = screens.title_view(0.0)     # the last title shot; a run's camera swoops down from it
        self.messages = screens.Messages()
        self.fall: screens.TitleFall | None = None
        self.fx = Fx()                           # trails, shockwaves, embers, dust: looks only
        self.moments = Moments()                 # flares on the disk, drawn by the black-hole shader
        self.show_grid = False                   # G: a faint grid, for seeing the lens bend the plane
        self.show_rings = False
        self.slow = False
        self.accumulator = 0.0
        self.clock = 0.0                         # real seconds since the game opened
        self.disk_time = 0.0                     # drives the disk's spin; stops while paused
        self.state = start_state
        self.state_since = 0.0
        self.run_started = -math.inf             # clock time the current run began (for the camera swoop)
        self.hangar = screens.Hangar()           # the title's menu: mode, difficulty, ship and the two volumes
        self.volume_sent = tuple(self.hangar.volumes)   # the volumes the sound has: it starts full
        self.settings_path = settings_path
        if settings_path is not None:
            settings.load(settings_path, self.hangar)
        self.send_volume(tick=False)             # the saved volumes, if any are below full
        self.settings_saved = settings.of(self.hangar)   # what the file holds, as far as the game knows
        self.settings_seen = self.settings_saved          # the choices last frame (keep_settings)
        self.settings_since = 0.0                         # and the clock time they last changed
        self.dragging: int | None = None         # the volume slider the mouse holds, if any (its place in screens.VOLUMES)
        self.pause_row = 0                       # the pause screen's chosen slider, which the keys move (the same)
        self.best: dict[tuple[str, str], int] = {}    # the session's best score in each mode on each difficulty (best_key)
        self.new_best = False
        self.shown_score = 0.0
        self.fire_was = False
        self.start_was = False
        self.click_was = False
        self.button_was = False
        self.nav_was = (0, 0)                  # the menu's last move direction (x, y), each -1, 0 or 1
        self.cursor_was = None
        self.fire_gate = False                   # the press that started a run doesn't also fire
        self.weapon_gate = False                 # the weapon's button, pressed while the pick screen was up, fires nothing
        self.frame_events = []
        self.pilot = None                        # if set, pilot(world) -> Actions flies instead of the player (tools, demos)
        self.offered_at: float | None = None     # clock time the world's upgrade offers appeared (pick_open)
        self.pick_choice = 0                     # the pick screen's chosen card
        self.pick_sent: int | None = None        # the card picked, for the next step's Actions.pick
        self.screenshots = 0
        self.last_pick = None
        self.shown_companion = None              # the companion hole as the last frame drew it, for picking
        self.cpu = dict(sim=[], draw=[])
        self.steps_this_frame = 0

    # ------------------------------------------------------------ states
    def set_state(self, state: str) -> None:
        if state != PAUSED:
            self.close_overlay()                 # P, Q, the pad's Start: whatever leaves the pause screen closes it
        self.state = state
        self.state_since = self.clock
        self.dragging = None                     # a slider held on one screen isn't held on the next

    def in_state(self) -> float:
        return self.clock - self.state_since

    def new_run(self) -> None:
        from_title = self.state == TITLE
        self.world = World(seed=self.seed + self.runs, tuning=run_tuning(self.hangar, self.tuning))
        self.runs += 1
        self.messages = screens.Messages()
        self.fx.reset()
        self.moments.reset()
        self.shown_companion = None
        self.fall = screens.TitleFall(self.world, np.random.default_rng(self.runs)) if from_title else None
        self.run_started = self.clock if from_title else -math.inf
        self.shown_score = 0.0
        self.new_best = False
        self.accumulator = 0.0
        self.rig.snap = True
        self.fire_gate = True
        self.weapon_gate = False
        self.offered_at, self.pick_choice, self.pick_sent = None, 0, None
        self.set_state(PLAYING)
        if self.sound is not None:
            self.sound.stop()                    # whatever the last run left ringing
            self.sound.ui("start")

    def title_world(self) -> World:
        """A fresh hole behind the title. The title is laid out around the first sector's hole, so it
        shows that one even when --sector or --boss starts the runs later, around a grown hole."""
        t = self.tuning
        return World(seed=self.seed + self.runs,
                     tuning=t if t.start_sector == 1 and not t.start_at_boss
                     else dataclasses.replace(t, start_sector=1, start_at_boss=False))

    def to_title(self) -> None:
        self.world = self.title_world()
        self.messages = screens.Messages()
        self.fx.reset()
        self.moments.reset()
        self.shown_companion = None
        self.fall = None
        self.set_state(TITLE)
        if self.sound is not None:
            self.sound.stop()

    def toggle_pause(self) -> None:
        if self.state not in (PLAYING, PAUSED):
            return
        self.set_state(PAUSED if self.state == PLAYING else PLAYING)
        if self.sound is not None:
            self.sound.ui("pause" if self.state == PAUSED else "resume")

    # ------------------------------------------------------------ the how-it-works overlay
    def switches(self) -> overlay.Switches:
        """The grey-box switches a page's show me may use, as they are now."""
        r = self.renderer
        return overlay.Switches(self.show_grid, self.show_rings, r.bloom_on, r.debug, r.half_res)

    def set_switches(self, switches: overlay.Switches) -> None:
        r = self.renderer
        self.show_grid, self.show_rings = switches.grid, switches.rings
        r.bloom_on, r.debug, r.half_res = switches.bloom, switches.debug, switches.half_res

    def overlay_frame(self, alpha: float) -> overlay.Frame:
        """What the overlay reads of this frame, as the frame draws it."""
        world, r = self.world, self.renderer
        return overlay.Frame(world=world, alpha=alpha, uniforms=self.moments.uniforms(self.disk_time, world.rs),
                             view=self.view(), width=r.width, height=r.height,
                             companion=scene.companion_at(world, alpha), fx=self.fx,
                             engines=self.hangar.chosen_ship.engines, score=int(round(self.shown_score)))

    def can_open_overlay(self) -> bool:
        """In play or on the pause screen; not on the title, the pick screen or game over."""
        return self.state == PAUSED or (self.state == PLAYING and not self.pick_open())

    def open_overlay(self) -> None:
        """Open it at what is on screen (overlay.opening_page). Opened in play, it pauses first,
        with the game's own pause."""
        if self.overlay is not None or not self.can_open_overlay():
            return
        if self.state == PLAYING:
            self.toggle_pause()
        page = overlay.opening_page(self.overlay_frame(self.accumulator / DT))
        self.overlay = overlay.Overlay(page, self.switches())
        self.dragging = None

    def close_overlay(self) -> None:
        """The one way it closes: every switch back as it was when it opened. The game stays as
        it is, paused when it is closed with its own key or Esc."""
        if self.overlay is None:
            return
        self.set_switches(self.overlay.opened)
        self.overlay = None

    def toggle_overlay(self) -> None:
        if self.overlay is None:
            self.open_overlay()
        else:
            self.close_overlay()

    def turn_overlay(self, step: int) -> None:
        """The next page (step 1) or the one before (-1), round all of them, with every switch put back."""
        o = self.overlay
        self.set_switches(o.opened)
        o.page = (o.page + step) % len(overlay.PAGES)
        if self.sound is not None:
            self.sound.ui("select")

    def show_overlay(self) -> None:
        """Space, Enter or the pad's A: the page's show me, one step a press."""
        o = self.overlay
        self.set_switches(overlay.show_next(overlay.PAGES[o.page], self.switches(), o.opened))

    def pick_open(self) -> bool:
        """The pick screen is up: between sectors the world offers upgrades, screens.PICK_DELAY has
        passed since they appeared, and none has been picked yet. The world waits meanwhile."""
        return (self.state == PLAYING and bool(self.world.offers) and self.pick_sent is None
                and self.offered_at is not None and self.clock - self.offered_at >= screens.PICK_DELAY)

    def send_pick(self, card: int) -> None:
        """Take this card: the next step carries it as Actions.pick. The press doesn't also fire."""
        if 0 <= card < len(self.world.offers):
            self.pick_sent = card
            self.fire_gate = True

    def pick_input(self, raw, nav: tuple[int, int], click_pressed: bool, confirm_pressed: bool, moved: bool) -> bool:
        """The pick screen: left and right choose a card, hovering the mouse over one chooses it, and
        a click on a card or a confirming press (Space, RT or Start) takes it, once PICK_LOCK
        has passed since the screen opened. Keys 1 to 3 and Enter are on_key's. Returns True when a
        press was taken here, so it doesn't also pause."""
        n = len(self.world.offers)
        before = self.pick_choice
        if self.clock - self.offered_at - screens.PICK_DELAY < PICK_LOCK:
            click_pressed = confirm_pressed = False
        if nav[0]:
            self.pick_choice = (self.pick_choice + nav[0]) % n
        hit = None
        if raw.cursor is not None:
            mapped = self.renderer.window_to_image(self.window, *raw.cursor)
            if mapped is not None:
                hit = screens.pick_hit(n, *mapped, self.renderer.width, self.renderer.height)
            if hit is not None and (moved or click_pressed):
                self.pick_choice = hit
        if click_pressed and hit is not None:
            self.send_pick(hit)
        elif confirm_pressed and not click_pressed:      # a click beside the cards takes nothing
            self.send_pick(self.pick_choice)
        if self.pick_sent is None and self.pick_choice != before and self.sound is not None:
            self.sound.ui("select")
        return self.pick_sent is not None

    def menu_presses(self, raw) -> tuple[int, int]:
        """This frame's presses of left/right and up/down (keys, d-pad or stick) for the menus:
        -1, 0 or 1 each, counted when pressed, not while held. Read every frame in every state,
        so a key still held when the game pauses isn't taken for a press on the pause screen."""
        held = tuple(1 if v > 0.5 else (-1 if v < -0.5 else 0) for v in raw.move)
        was, self.nav_was = self.nav_was, held
        return tuple(n if n != w else 0 for n, w in zip(held, was))

    def hangar_input(self, raw, click_pressed: bool, nav: tuple[int, int], moved: bool) -> bool:
        """The title's menu. Left and right (nav) change the chosen row's value, up and down choose
        the row; the mouse picks the row it is over (moved: it has just moved), and a click on an
        arrow or a value changes it. The volume sliders' own hovering, clicks and drags are
        volume_input's. Returns True when a click landed on the menu, anywhere on its block
        (screens.over_menu), which then doesn't start the run."""
        h = self.hangar
        nx, ny = nav
        changed = False
        if nx:
            h.change(h.row, nx, self.clock)
            changed = h.row < screens.VOLUME_ROW     # a volume ticks once the sound has it (send_volume)
        if ny:
            h.move_row(-ny)                       # up the screen is the row above
            changed = True
        on_menu = False
        if raw.cursor is not None:
            w, ht = self.renderer.width, self.renderer.height
            mapped = self.renderer.window_to_image(self.window, *raw.cursor)
            hit = None if mapped is None else screens.menu_hit(*mapped, w, ht)
            if hit is not None:
                row, step = hit
                if moved and row != h.row and self.dragging is None:
                    h.row = row                   # hovering picks the row, unless a slider is held
                if click_pressed:
                    on_menu = True
                    if step:
                        h.change(row, step, self.clock)
                        changed = True
                    else:
                        h.row = row
            if click_pressed and mapped is not None and screens.over_menu(*mapped, w, ht):
                on_menu = True                    # even where it lands on nothing, such as between two rows
        if changed and self.sound is not None:
            self.sound.ui("select")
        return on_menu

    def sliders(self) -> list[screens.Slider]:
        """The volume sliders' places on this screen, in screens.VOLUMES' order; none on a screen
        without them."""
        r = self.renderer
        if self.state == TITLE:
            return screens.title_sliders(r.width, r.height)
        if self.state == PAUSED:
            return screens.pause_sliders(r.width, r.height)
        return []

    def volume_input(self, raw, click_pressed: bool, nav: tuple[int, int], moved: bool) -> bool:
        """The volume sliders, on the title and the pause screen. A press on an arrow moves its
        slider a notch; a press between the arrows takes hold of it there, and it follows the
        mouse until let go. Hovering over a slider (moved: the mouse has just moved) or pressing
        it makes it the chosen one, its menu row on the title, though not while another is held.
        While paused, up and down choose a slider and left and right move it (on the title,
        hangar_input does that). Returns True when a press landed on a slider, so it doesn't also
        start a run."""
        sliders = self.sliders()
        if not sliders or not raw.click:
            self.dragging = None
        if not sliders:
            return False
        h = self.hangar
        if self.state == PAUSED:
            if nav[1]:
                self.pause_row = (self.pause_row - nav[1]) % len(sliders)    # up the screen is the slider above
                if self.sound is not None:
                    self.sound.ui("select")
            if nav[0]:
                h.set_volume(self.pause_row, h.volumes[self.pause_row] + nav[0])
        on = False
        mapped = None if raw.cursor is None else self.renderer.window_to_image(self.window, *raw.cursor)
        if mapped is not None:
            if click_pressed and screens.over_sliders(sliders, *mapped):
                on = True                         # even between two sliders, where it moves neither
            for i, sl in enumerate(sliders):
                hit = screens.slider_hit(sl, *mapped)
                if hit is None:
                    continue
                if click_pressed or (moved and self.dragging is None):
                    if self.state == TITLE:
                        h.row = screens.VOLUME_ROW + i
                    else:
                        self.pause_row = i
                if click_pressed:
                    on = True
                    step, share = hit
                    if step:
                        h.set_volume(i, h.volumes[i] + step)
                    elif share is not None:
                        self.dragging = i
            if self.dragging is not None:
                share = screens.slider_share(sliders[self.dragging], mapped[0])
                h.set_volume(self.dragging, round(share * screens.VOLUME_STEPS))
        self.send_volume()
        return on

    def send_volume(self, tick: bool = True) -> None:
        """Hand the sound each slider's level that changed, then tick once at the new levels. Only
        then: once at start-up for a saved volume below full (with no tick), and whenever the
        player moves a slider. Nothing is sent every frame, and never the master, so a level a
        tool set itself stays (check_sound mutes the mixer while it drives a real sound card)."""
        volumes = tuple(self.hangar.volumes)
        if volumes == self.volume_sent:
            return
        if self.sound is not None:
            for bus, steps, was in zip(screens.VOLUMES, volumes, self.volume_sent):
                if steps != was:
                    self.sound.set_volume(bus, steps / screens.VOLUME_STEPS)
            if tick:
                self.sound.ui("select")
        self.volume_sent = volumes

    def keep_settings(self) -> None:
        """Write the title's choices to the settings file once they have sat still for SAVE_AFTER
        seconds, so a drag is written once, when it stops. Never during a run, where a slow disk
        could cost a frame: a change made just before a run starts waits for the next pause or
        game over, or for the game to close (run())."""
        if self.settings_path is None:
            return
        choices = settings.of(self.hangar)
        if choices != self.settings_seen:
            self.settings_seen, self.settings_since = choices, self.clock
        elif self.state != PLAYING and self.clock - self.settings_since >= SAVE_AFTER:
            self.save_settings()

    def save_settings(self) -> None:
        """Write the title's choices now, if they differ from what the file holds. A write that
        fails says so once (settings.save), and isn't tried again until they change."""
        if self.settings_path is None:
            return
        choices = settings.of(self.hangar)
        if choices != self.settings_saved:
            settings.save(choices, self.settings_path)
            self.settings_saved = choices

    @property
    def muted(self) -> bool:
        """The game is silent: M has muted it, or there is no sound at all (--mute, no sound
        card), so the sliders say MUTED rather than a level nobody hears."""
        return self.sound is None or self.sound.muted

    def over_for(self) -> float:
        """The game-over screen's clock: seconds since the run ended. A won run's is held back
        while a banner is still up, so the win screen never shows under one (screens.win_since)."""
        since = self.in_state()
        return screens.win_since(since, self.clock, self.messages) if self.world.won else since

    def can_restart(self) -> bool:
        """Fire starts a run: on the title, and on the game-over screen once it has said so. A won
        run's screen comes later than a lost one's, and its lock with it (screens.restart_lock)."""
        return self.state == TITLE or (self.state == GAME_OVER
                                       and self.over_for() > screens.restart_lock(self.world))

    def view(self):
        """The camera this frame: the title shot, the swoop down to the ship as a run starts, or the rig."""
        if self.state == TITLE:
            self.title_view = screens.title_view(self.clock)
            return self.title_view
        k = (self.clock - self.run_started) / screens.START_BLEND
        return blend(self.title_view, self.rig.view(), k) if k < 1.0 else self.rig.view()

    # ------------------------------------------------------------ one frame
    def frame(self, frame_dt: float, draw: bool = True) -> None:
        self.clock += frame_dt
        raw = self.devices.poll()
        fire_pressed, start_pressed = raw.fire and not self.fire_was, raw.start and not self.start_was
        click_pressed = raw.click and not self.click_was
        button_pressed = raw.button and not self.button_was
        self.fire_was, self.start_was, self.click_was, self.button_was = raw.fire, raw.start, raw.click, raw.button
        back_pressed, confirm_pressed = raw.back and not self.back_was, raw.confirm and not self.confirm_was
        self.back_was, self.confirm_was, self.pad_last = raw.back, raw.confirm, raw.gamepad
        nav = self.menu_presses(raw)
        moved = raw.cursor != self.cursor_was     # hovering picks what the mouse is over only as it moves
        self.cursor_was = raw.cursor
        on_menu = self.state == TITLE and self.hangar_input(raw, click_pressed, nav, moved)
        if self.overlay is None:
            on_menu = self.volume_input(raw, click_pressed, nav, moved) or on_menu
        else:                                    # the pause screen's sliders rest: left and right turn the pages
            if nav[0]:
                self.turn_overlay(nav[0])
            if confirm_pressed:
                self.show_overlay()
        picked = self.pick_open() and self.pick_input(raw, nav, click_pressed, button_pressed or start_pressed, moved)
        if (fire_pressed or start_pressed) and self.can_restart() and not on_menu:
            self.new_run()
        elif start_pressed and not picked:
            self.toggle_pause()
        if back_pressed:
            self.toggle_overlay()
        if self.fire_gate and not raw.fire:
            self.fire_gate = False
        if raw.weapon and (self.pick_open() or self.pick_sent is not None):    # the world waits, or takes
            self.weapon_gate = True              # its card this frame: a press now is not a shot when it goes on
        elif self.weapon_gate and not raw.weapon:
            self.weapon_gate = False
        self.keep_settings()

        world = self.world
        view = self.view()
        aim_point = None
        mapped = None
        if raw.cursor is not None and self.state != TITLE:
            mapped = self.renderer.window_to_image(self.window, *raw.cursor)     # None while minimised
        if mapped is not None:
            px, py = mapped
            if 0.0 <= px <= self.renderer.width and 0.0 <= py <= self.renderer.height:
                nx, ny = pixel_to_ndc(px, py, self.renderer.width, self.renderer.height)
                hit = pick(view, nx, ny, self.renderer.aspect, world.rs, self.shown_companion)
                if hit is not None:
                    aim_point = hit[1], hit[2]
                self.last_pick = hit
        right, up = view.ground_axes()
        actions = to_actions(raw, right, up, world.ship.pos[0], aim_point)
        if self.fire_gate:
            actions.fire = False
        if self.weapon_gate:
            actions.weapon = False

        start = time.perf_counter()
        running = self.state in (PLAYING, GAME_OVER) and not self.pick_open()    # the world waits for the pick
        rate = (0.25 if self.slow else 1.0) if running else 0.0
        if running:
            self.accumulator += min(frame_dt, 0.25) * rate
        self.frame_events = []
        steps = 0
        while self.accumulator >= DT and steps < MAX_STEPS_PER_FRAME:
            act = self.pilot(world) if self.pilot is not None else actions
            if self.pick_sent is not None:
                act.pick = self.pick_sent
            world.step(act)
            self.frame_events.extend(world.events)       # each step clears world.events
            self.accumulator -= DT
            steps += 1
            if not world.offers:
                self.pick_sent = None
        if steps == MAX_STEPS_PER_FRAME:
            self.accumulator = min(self.accumulator, DT)
        self.steps_this_frame = steps
        if not world.offers:
            self.offered_at = None
        elif self.offered_at is None:                    # a sector was just cleared: the pick screen opens soon
            self.offered_at, self.pick_choice = self.clock, 0
        if self.state == PLAYING and world.game_over:
            self.new_best = record_best(self.best, world)
            self.set_state(GAME_OVER)
        self.messages.feed(self.frame_events, world, self.clock)
        self.fx.feed(self.frame_events, world)
        self.moments.feed(self.frame_events, self.disk_time, world)
        if self.sound is not None:
            listener = (self.rig.target.x, self.rig.target.y)     # the point the camera looks at
            self.sound.feed(self.frame_events, world, self.clock, listener, right)
            self.sound.update(self.state, world, running)
        if self.fall is not None:
            self.fall.update(steps * DT, world)
            if self.fall.done:
                self.fall = None
        self.shown_score += (world.score - self.shown_score) * min(1.0, frame_dt * SCORE_ROLL)
        if abs(world.score - self.shown_score) < 1.0:
            self.shown_score = float(world.score)
        self.cpu["sim"].append((time.perf_counter() - start) * 1000.0)

        start = time.perf_counter()
        moved = frame_dt * (1.0 if self.state == TITLE else rate)    # how far the picture moves on (not while paused)
        self.disk_time += moved
        alpha = self.accumulator / DT
        self.fx.update(world, moved, alpha)
        if not draw:
            if self.state != TITLE:
                self.rig.update(world.ship.pos[0], world.ship.vel[0] if world.player_alive else np.zeros(2),
                                world.rs, frame_dt)
            return
        if world.player_alive:
            ship_pos = world.ship.prev_pos[0] + (world.ship.pos[0] - world.ship.prev_pos[0]) * alpha
            ship_vel = world.ship.vel[0]
        else:
            ship_pos, ship_vel = world.ship.pos[0], np.zeros(2)
        if self.state != TITLE:
            self.rig.update(ship_pos, ship_vel, world.rs, frame_dt)
        instances, hud_rows = self.draw_lists(alpha)
        r = self.renderer
        inset = screens.hangar_inset(self.hangar, self.clock, r.width, r.height) if self.state == TITLE else None
        companion = scene.companion_at(world, alpha)
        r.render(self.view(), world.rs, self.disk_time, instances, hud=hud_rows,
                 moments=self.moments.uniforms(self.disk_time, world.rs), inset=inset, companion=companion)
        self.shown_companion = companion               # what the mouse aims through next frame
        self.renderer.present(self.window)
        self.cpu["draw"].append((time.perf_counter() - start) * 1000.0)

    def draw_lists(self, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """The play-plane sprites and the HUD rows for this frame."""
        world, r = self.world, self.renderer
        w, h, now, flight = r.width, r.height, self.clock, self.tuning.flight
        style = self.hangar.chosen_ship
        if self.state == TITLE:
            parts = [scene.grid(self.tuning.arena_radius)] if self.show_grid else []
            parts += [self.fx.under(world, alpha, style, ship_shown=False),
                      screens.hangar_plane(self.hangar, now), screens.title_plane()]
            best = self.best.get(best_key(run_tuning(self.hangar, self.tuning)), 0)    # the key its run will write
            return np.concatenate(parts), screens.title_hud(self.hangar, best, flight, w, h, now, self.muted)
        t = world.time + alpha * DT
        parts = [scene.build(world, alpha, t, self.show_grid, self.show_rings, style,
                             under=self.fx.under(world, alpha, style), over=self.fx.over(world, alpha)),
                 self.messages.plane_rows(now)]
        if self.fall is not None:
            parts.append(self.fall.rows())
        instances = np.concatenate(parts)
        score = int(round(self.shown_score))
        if self.state == PAUSED:
            ui = screens.pause_hud(world, score, flight, self.rig.mode, (self.rig.elev_far, self.rig.elev_near),
                                   w, h, now, ship=style.name, volumes=tuple(self.hangar.volumes),
                                   chosen=self.pause_row, muted=self.muted, overlay=self.overlay is not None)
            if self.overlay is not None:
                marks = self.overlay.marks_for(self.overlay_frame(alpha))
                ui = screens.cat([ui, overlay.rows(self.overlay, self.switches(), self.pad_last, marks, w, h)])
        elif self.state == GAME_OVER:
            best = self.best.get(best_key(world.tuning), 0)
            ui = screens.game_over_hud(world, best, self.new_best, self.over_for(), w, h, now)
        else:
            ui = screens.play_hud(world, score, flight, w, h, now)
            if self.pick_open():
                ui = screens.cat([ui, screens.pick_hud(world, self.pick_choice, w, h, now,
                                                       self.offered_at + screens.PICK_DELAY)])
        return instances, screens.cat([ui, self.messages.hud_rows(now, w, h)])

    def status(self, fps: float) -> str:
        w, v = self.world, self.rig.view()
        gpu = self.renderer.gpu_ms()
        cpu = {k: (float(np.mean(s)) if s else 0.0) for k, s in self.cpu.items()}
        for s in self.cpu.values():
            s.clear()
        speed = float(np.hypot(*w.ship.vel[0])) if w.player_alive else 0.0
        r = float(np.hypot(*w.ship.pos[0]))
        run = (f"wave {w.director.wave} ({w.director.state})" if w.tuning.waves else "sandbox")
        if w.tuning.waves and w.tuning.campaign:
            run = f"sector {sectors.number_of(w.director.wave)} {run}"
        return (f"Infall | {self.state} | {run} | {w.tuning.flight} | cam {self.rig.mode} {self.rig.elevation:.0f}deg "
                f"(seen from hole {v.hole_elevation():.0f}deg) | r_s {w.rs:.2f} | ship r {r:.1f} v {speed:.1f} | "
                f"lives {w.lives} hull {w.hull} score {w.score} x{w.multiplier} kills {w.kills} "
                f"swallowed {w.swallowed} | "
                f"{fps:.0f} fps, GPU {sum(gpu.values()):.2f} ms (hole {gpu['black hole']:.2f}), "
                f"CPU sim {cpu['sim']:.2f} draw {cpu['draw']:.2f} ms")

    # ------------------------------------------------------------ keys
    def on_key(self, key: int) -> None:
        w, t, rig, ren = self.world, self.world.tuning, self.rig, self.renderer
        playing = self.state in (PLAYING, PAUSED)
        if key == glfw.KEY_ESCAPE:
            if self.overlay is not None:
                self.close_overlay()             # back to the pause screen
            elif self.state == TITLE:
                glfw.set_window_should_close(self.window, True)
            elif self.state == GAME_OVER:
                self.to_title()
            else:
                self.toggle_pause()
        elif key in OVERLAY_KEYS:
            self.toggle_overlay()
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_SPACE) and self.overlay is not None:
            self.show_overlay()
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            if self.can_restart():
                self.new_run()
            elif self.pick_open():
                self.send_pick(self.pick_choice)
        elif key in PICK_KEYS and self.pick_open():
            self.send_pick(PICK_KEYS[key])
        elif key == glfw.KEY_P:
            self.toggle_pause()
        elif key == glfw.KEY_Q:
            if self.state == PAUSED:
                self.to_title()
        elif key == glfw.KEY_M:
            if self.sound is None:
                print("sound: off (no sound card or no audio package; see the start-up message)")
            else:
                print(f"sound: {'muted' if self.sound.toggle_mute() else 'on'}")
        elif key == glfw.KEY_F1:
            print(HELP)
        elif key == glfw.KEY_F:
            # Each run plays a copy of self.tuning set for its difficulty: change both, so it lasts
            t.flight = self.tuning.flight = FLIGHT_MODELS[(FLIGHT_MODELS.index(t.flight) + 1) % len(FLIGHT_MODELS)]
            print(f"flight model: {t.flight}")
        elif key == glfw.KEY_V:
            rig.mode = CHASE if rig.mode == NORTH else NORTH
            print(f"camera: {rig.mode}")
        elif key == glfw.KEY_R:
            self.show_rings = not self.show_rings
        elif key == glfw.KEY_G:
            self.show_grid = not self.show_grid
        elif key == glfw.KEY_N:
            t.waves = self.tuning.waves = not t.waves
            print(f"waves: {'on' if t.waves else 'off (sandbox)'}")
        elif key == glfw.KEY_K and playing:
            w.enemies.kill(w.enemies.live())
            if not t.waves:
                beam.stop(w.beam)                 # the sandbox's: a sector's own beam stays with its sector
        elif key in WEAPON_KEYS and playing and not t.waves and not w.offers:   # not while cards are on offer
            w.give_weapon(WEAPON_KEYS[key])
            print(f"weapon: {WEAPON_KEYS[key]}")
        elif key in SANDBOX_KEYS and playing:
            # Bring one in at the arena's edge, on the ship's side of the hole
            ref = w.ship.pos[0] if w.player_alive else np.array([0.0, 1.0])
            a = math.atan2(ref[1], ref[0]) + float(w.fx_rng.uniform(-0.6, 0.6))
            r = t.arena_radius + 4.0
            w.spawn_enemy(SANDBOX_KEYS[key], r * math.cos(a), r * math.sin(a))
            if SANDBOX_KEYS[key] == SHADE and w.beam.phase == beam.OFF:
                beam.start(w.beam, w.rng)         # the Shade's shield burns off only in the beam's sweeps
        elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
            if t.waves:
                print("the hole's size follows the waves; press N for the sandbox first")
            else:
                step = 0.25 if key == glfw.KEY_RIGHT_BRACKET else -0.25
                w.set_rs(min(3.0, max(0.5, w.rs + step)))
                print(f"r_s = {w.rs:.2f}")
        elif key == glfw.KEY_T:
            self.slow = not self.slow
        elif key == glfw.KEY_PAGE_UP:
            rig.elev_far = min(80.0, rig.elev_far + 5.0)
            print(f"camera tilt far {rig.elev_far:.0f} deg")
        elif key == glfw.KEY_PAGE_DOWN:
            rig.elev_far = max(20.0, rig.elev_far - 5.0)
            print(f"camera tilt far {rig.elev_far:.0f} deg")
        elif key == glfw.KEY_HOME:
            rig.elev_near = min(70.0, rig.elev_near + 5.0)
            print(f"camera tilt near {rig.elev_near:.0f} deg")
        elif key == glfw.KEY_END:
            rig.elev_near = max(15.0, rig.elev_near - 5.0)
            print(f"camera tilt near {rig.elev_near:.0f} deg")
        elif key == glfw.KEY_H:
            ren.half_res = not ren.half_res
        elif key == glfw.KEY_B:
            ren.bloom_on = not ren.bloom_on
        elif key == glfw.KEY_C:
            ren.debug = 0 if ren.debug else 1
        elif key == glfw.KEY_F12:
            SCRATCH.mkdir(parents=True, exist_ok=True)
            self.screenshots += 1
            path = SCRATCH / f"live-{time.strftime('%Y%m%d-%H%M%S')}-{self.screenshots}.png"
            ren.screenshot().save(path)
            print(f"saved {path}")

    def on_scroll(self, dy: float) -> None:
        k = 0.9 ** dy
        self.rig.distance_far = min(200.0, max(25.0, self.rig.distance_far * k))
        self.rig.distance_near = min(200.0, max(20.0, self.rig.distance_near * k))


def run(window, game: Game) -> None:
    print(HELP)

    def on_press(win, key, sc, action, mods):
        if action == glfw.PRESS and not (key == glfw.KEY_TAB and mods & glfw.MOD_ALT):    # Alt+Tab is the system's
            game.on_key(key)

    glfw.set_key_callback(window, on_press)
    glfw.set_scroll_callback(window, lambda win, dx, dy: game.on_scroll(dy))
    cursor = glfw.create_standard_cursor(glfw.CROSSHAIR_CURSOR)
    glfw.set_cursor(window, cursor)
    previous = time.perf_counter()
    title_at, frames = previous, 0
    while not glfw.window_should_close(window):
        glfw.poll_events()
        if glfw.get_window_attrib(window, glfw.ICONIFIED):
            # Minimised: nothing to draw or aim at. Pause a run, and wait for the window to come
            # back without spinning the CPU and GPU. A frame with no time and no drawing still
            # tells the sound the game is paused, so the engine and the hum go quiet.
            if game.state == PLAYING:
                game.toggle_pause()
            game.frame(0.0, draw=False)
            glfw.wait_events_timeout(0.1)
            previous = time.perf_counter()
            continue
        now = time.perf_counter()
        game.frame(now - previous)
        previous = now
        glfw.swap_buffers(window)
        frames += 1
        if now - title_at > 0.5:
            glfw.set_window_title(window, game.status(frames / (now - title_at)))
            title_at, frames = now, 0
    game.save_settings()                         # whatever changed in the last second
    glfw.destroy_cursor(cursor)


def smoke(window, game: Game, seconds: float) -> None:
    """The real frame loop in a hidden window, with nobody at the controls, for a test. The game
    should be made with start_state=PLAYING, or the simulation never steps."""
    start = previous = time.perf_counter()
    frames = 0
    sound = game.sound if game.sound is not None and game.sound.device is None else None
    sound_ok = True
    while time.perf_counter() - start < seconds:
        glfw.poll_events()
        now = time.perf_counter()
        game.frame(now - previous)
        if sound is not None:                    # no sound card here: mix each frame's share now
            sound_ok &= bool(np.isfinite(sound.pull(now - previous)).all())
        previous = now
        glfw.swap_buffers(window)
        frames += 1
    print(game.status(frames / (time.perf_counter() - start)))
    w = game.world
    finite = all(np.isfinite(p.pos[p.live()]).all() for p in w.pools)
    if sound is not None:
        m = sound.mixer
        print(f"sound (mixed, not played): {sum(m.started.values())} cues started "
              f"({', '.join(f'{k} {n}' for k, n in m.started.most_common(5))}), most voices {m.most_voices}, "
              f"loudest before the limiter {m.peak:.2f}, all finite: {sound_ok}")
    ok = finite and sound_ok and w.steps > 0
    print(f"smoke test: {frames} frames, {w.steps} steps, sim time {w.time:.2f} s, state {game.state}, "
          f"all positions finite: {finite} -> {'PASS' if ok else 'FAIL'}")
