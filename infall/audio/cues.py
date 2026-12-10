"""Which sound each happening makes, and how the beds follow the game.

feed() turns a frame's events (World.events from every step of the frame) into cues:
- The events of one cue in one frame play together: at most `per_frame` of them (the nearest
  first), a little louder when there are many, and none if the cue started less than `gap`
  seconds ago. A frame can hold up to 8 steps, and a group of enemies arrives or dies at once,
  so this keeps a burst from turning into a wall of noise.
- A sound is panned by where it happened: along the screen's right-hand direction, from the
  point the camera looks at. It is quieter the farther away it is.
- The variant (a slightly different take of the same cue) comes from this layer's own random
  generator, never the world's, so sound can't change how a game plays.
- Once per wave boundary the music swells: when the hole grows, with its rumble, or else when
  the next wave starts. A boss coming in swells it too, unless it swelled less than SWELL_GAP
  seconds before, about as long as a swell lasts.
ui() plays the cues with no event behind them: start, pause, resume and select. Pausing holds
every cue still ringing where it is, and going on lets them go on, so a sound that tells the
player when (the beam's warning) stays in step with the world.
update() sets the beds and the music every frame from the game's state:
- The hole's hum deepens as the hole grows, in steps of the music's scale, sliding from note to
  note, so it is always in tune under the music.
- The engine follows the ship's thrust.
- The music plays music.py's mixes: the title's on the title, then a tier chosen by the wave,
  so layers join as the waves rise; less of it while paused, and a calm mix at game over. A
  change of mix is a crossfade, made by the mixer's deck. The music (MusicLoader in store.py)
  comes from a build kept on disk, made by a process of its own the first time.
The two volume sliders (set_volume) set the mixer's music and effects levels, M (toggle_mute) its
master level, and only when the game asks: when the player uses them, and once at start-up for
a saved volume below full. Nothing here sends a level on its own, so a tool that mutes the mixer
itself (check_sound) stays muted. Moving a slider undoes M's mute, and only then sends the
master too.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..screens import GAME_OVER, PAUSED, PLAYING, TITLE
from ..sim import waves
from ..sim.kinds import (BEAM_SWEEPS, BEAM_WARNS, BOSS_ARRIVES, BOSS_FALLS, BRUTE, DART, DRONE, GIANT, GUNNER,
                         ORBITER, SHADE, SHIELD_DOWN, SHIELD_UP, WEAPON_CHARGED, WEAPON_EMPTY, WEAPON_LANCE,
                         WEAPON_PULSE)
from ..sim.world import Event, World
from . import music
from .mixer import Mixer
from .synth import SAMPLE_RATE


@dataclass(frozen=True)
class Rule:
    gain: float              # how loud it plays
    gap: float = 0.0         # seconds before it may start again
    voices: int = 4          # at most this many at once (the oldest is cut)
    per_frame: int = 1       # at most this many started in one frame (the nearest first)
    delay: float = 0.0       # seconds after its event that it starts
    centred: bool = False    # not placed: it plays in the middle, at full level


RULES: dict[str, Rule] = {
    "shot": Rule(0.30, gap=0.05, voices=3),
    "hit": Rule(0.28, gap=0.03, voices=4),
    "kill_small": Rule(0.55, gap=0.02, voices=4, per_frame=2),
    "kill_medium": Rule(0.65, gap=0.02, voices=4, per_frame=2),
    "kill_big": Rule(0.85, voices=2),
    "swallow": Rule(0.75, gap=0.1, voices=3, per_frame=2),
    "spawn": Rule(0.30, gap=0.2, voices=2),
    "enemy_shot": Rule(0.30, gap=0.05, voices=4, per_frame=2),
    "player_hit": Rule(0.85, gap=0.2, voices=1),
    "player_died": Rule(1.0, voices=1),
    "player_swallowed": Rule(1.0, voices=1),
    "respawn": Rule(0.45, voices=1),
    "extra_life": Rule(0.6, voices=1, centred=True),
    "wave_start": Rule(0.6, voices=1, centred=True),
    "wave_clear": Rule(0.6, voices=1, centred=True),
    "hole_grows": Rule(0.8, voices=1, delay=0.8, centred=True),      # after the wave-clear chime
    "game_over": Rule(0.7, voices=1, delay=1.2, centred=True),       # after the last explosion
    "start": Rule(0.7, voices=1, centred=True),
    "pause": Rule(0.4, voices=1, centred=True),
    "resume": Rule(0.4, voices=1, centred=True),
    "select": Rule(0.3, voices=2, centred=True),
    # Phase 3's events, each starting from the rule of the cue that stood in for it
    "upgrade": Rule(0.6, voices=1, centred=True),                    # taken on the pick screen: as the extra ship's chime
    "boss_arrives": Rule(0.6, voices=1, centred=True),               # as the wave's call; the music swells with it
    "boss_falls": Rule(0.6, voices=1, centred=True),                 # the win's music, over the boss's own end
    "rock_break": Rule(0.4, gap=0.02, voices=4, per_frame=2),        # dozens a minute in the belt: under a drone's kill
    "beam_warn": Rule(0.4, voices=1),                                # placed where the beam comes in, so it says which side;
                                                                     # over a spawn's 0.3, as it is the one to act on
    "beam_sweep": Rule(0.3, voices=1, centred=True),                 # the band crosses the whole plane: no one place
    "beam_burn": Rule(0.28, gap=0.03, voices=4),                     # as a shot's hit
    # The Shade. The burn is placed where it is caught, louder than one enemy's burn so it reads
    # through the sweep. The close is the same place and quieter, so the window shutting is heard
    # as the window, not as another flare. The win is centred, with the clear's chime, and under
    # that chime's gain so the two don't pile up. The Shade's death is under kill_big: boss_falls
    # is the moment's music, and this is the body burning away.
    "shield_down": Rule(0.55, voices=1),
    "shield_up": Rule(0.32, voices=1),
    "won": Rule(0.50, voices=1, centred=True),
    "kill_shade": Rule(0.72, voices=1),
    # The second weapon (phase 4). All four happen at the ship, so they play in the middle. The
    # gains were set against a late wave's fight mixed offline, the gun held and the music's last
    # tier under it (09-12-2026): placed anywhere in it, each stands out of it as often as a hit
    # does, or more.
    "weapon_pulse": Rule(0.7, voices=2, centred=True),               # over a drone's kill: the player's own blow;
                                                                     # both charges spent at once are heard
    "weapon_lance": Rule(0.6, voices=1, centred=True),               # a press while one burns does nothing, so the
                                                                     # next comes only as this one lets go
    "weapon_charged": Rule(0.2, gap=0.1, voices=1, centred=True),    # quiet; charges that come back together
                                                                     # (a swallow can bring two) tick once
    "weapon_empty": Rule(0.45, gap=0.1, voices=1, centred=True),     # the click is over before the gap is: a run
                                                                     # of dry presses never stacks
    # The tides' tear (phase 4, step 2), placed where the enemy was torn, by either hole. Its gain was set
    # against a late wave's fight mixed offline, the gun held and the music's last tier under it (10-12-2026):
    # its loudest 0.4 s is about 2 dB over the swallow's, which it outranks, and at 44 places its first 0.4 s
    # is over the fight's at 33, the swallow's at 21. Its caps come from three tear-on campaigns flown by the
    # autopilot: tears come in runs, up to 8 within one cue's length. Several in one frame play as one, a
    # little louder. A fourth at once cuts the oldest, mostly in its tail, as the swallow's three do; a cap of
    # two cut more than twice as many, nearly three in four of them in the first 0.9 s, through the swell.
    "torn": Rule(0.85, gap=0.1, voices=3, per_frame=1),
}

# Every kind of event in World.EVENT_KINDS is either here, a kill (by the enemy's kind), or SILENT.
EVENT_CUES: dict[str, str] = {
    "shot": "shot", "hit": "hit", "swallow": "swallow", "spawn": "spawn", "enemy_fire": "enemy_shot",
    "player_hit": "player_hit", "player_died": "player_died", "player_swallowed": "player_swallowed",
    "respawn": "respawn", "extra_life": "extra_life", "wave_start": "wave_start", "wave_clear": "wave_clear",
    "game_over": "game_over",
    "upgrade": "upgrade",          # an upgrade taken on the pick screen
    "boss": "boss_arrives",        # a boss comes in; PHASE_CUES gives its fall a sound of its own
    "rock_break": "rock_break",    # a rock of the belt breaks, big or small
    "beam": "beam_warn",           # the pulsar's warning; PHASE_CUES gives its sweep a sound of its own
    "beam_hit": "beam_burn",       # the beam burns an enemy
    "shield": "shield_down",       # the Shade's shield burns off; PHASE_CUES gives its return a sound of its own
    "won": "won",                  # the campaign's last sector is cleared
    "weapon": "weapon_pulse",      # the second weapon; PHASE_CUES gives each of its values a sound of its own
    "torn": "torn",                # the tides tore an enemy apart, whichever hole tore it: a voice of its own
}
KILL_CUES: dict[int, str] = {DRONE: "kill_small", DART: "kill_medium", GUNNER: "kill_medium", BRUTE: "kill_big",
                             ORBITER: "kill_big", GIANT: "kill_big", SHADE: "kill_shade"}
# Kinds with a sound for each value: a boss coming in or beaten, the beam warning or sweeping,
# the Shade's shield burning off or coming back, the second weapon firing (one for each weapon),
# a charge coming back and the dry click. cue_for picks from here; EVENT_CUES names the first.
PHASE_CUES: dict[str, dict[int, str]] = {
    "boss": {BOSS_ARRIVES: "boss_arrives", BOSS_FALLS: "boss_falls"},
    "beam": {BEAM_WARNS: "beam_warn", BEAM_SWEEPS: "beam_sweep"},
    "shield": {SHIELD_DOWN: "shield_down", SHIELD_UP: "shield_up"},
    "weapon": {WEAPON_PULSE: "weapon_pulse", WEAPON_LANCE: "weapon_lance", WEAPON_CHARGED: "weapon_charged",
               WEAPON_EMPTY: "weapon_empty"},
}
# Events that make no sound. A sector opens and closes in the same step as a wave starts or is
# cleared, whose chimes, the hole's rumble and the music's swell already mark the moment.
SILENT: frozenset[str] = frozenset({"sector_start", "sector_clear"})

# The beds' levels in each state, and how sound is placed
DRONE_LEVEL = {TITLE: 0.30, PLAYING: 0.22, PAUSED: 0.08, GAME_OVER: 0.18}
ENGINE_LEVEL = 0.14          # at full boost
PAN_SPAN = 45.0              # world units from the middle of the screen to the widest pan
MAX_PAN = 0.8                # never all the way to one side
FAR = 120.0                  # a sound this far away plays at half level

# The hum's pitch
HUM_NOTE = 33                # the hum's own note, A1 (55 Hz: synth.drone)
SCALE = (0, 2, 5, 7, 9)      # the notes it may sit on (MIDI % 12): C D F G A, the D minor pentatonic,
                             # which sits over every chord of the music's score (music.SCORE)
HUM_GLIDE = 3.0              # seconds the hum takes to slide an octave to its next note

# The music: music.py's mixes play at these levels beside the cues
MUSIC_TITLE = 0.85           # on the title, where the music is the show
MUSIC_PLAY = 0.84            # under play, game over and the swell: wave 1 about 6 dB under the cues and beds
                             # in a fight, the last tier about 3 dB under (tools/music_walk.py, 07-12-2026)
PAUSE_FADE = 0.5             # seconds per whole 0 to 1 when the game pauses or goes on: quicker than a change of mix
SWELL_CUES = ("hole_grows", "wave_start", "boss_arrives")   # the music swells with the first of these at a
                                                            # wave boundary, and as a boss comes in
SWELL_GAP = 9.0              # seconds: longer than the break between a wave's clear and the next start
VOLUME_CURVE = 2.0           # a bus's gain is its volume slider's level to this power: half way is 12 dB down
                             # (a straight line would leave it only 6 dB down, still loud), and full is exactly 1


def cue_for(e: Event) -> str | None:
    if e.kind in SILENT:
        return None
    if e.kind == "kill":
        return KILL_CUES[int(e.value)]
    if e.kind in PHASE_CUES:
        return PHASE_CUES[e.kind][int(e.value)]
    return EVENT_CUES[e.kind]


def hum_rate(free: float) -> float:
    """The hum's speed for a free speed (which falls smoothly as the hole grows): moved to the
    nearest note of SCALE, so the hum always sits in tune under the music."""
    note = HUM_NOTE + 12.0 * math.log2(max(free, 1e-3))
    near = range(math.floor(note) - 3, math.ceil(note) + 4)
    best = min((n for n in near if n % 12 in SCALE), key=lambda n: (abs(n - note), n))
    return 2.0 ** ((best - HUM_NOTE) / 12.0)


class Cues:
    def __init__(self, mixer: Mixer, seed: int = 0):
        self.mixer = mixer
        self.rng = np.random.default_rng([seed, 0x50D])     # its own: the world's generators stay untouched
        self.last: dict[str, float] = {}                     # cue name -> when it last started
        self.muted = False
        self.device = None                                   # what plays the mixer, if anything
        self.music = None                                    # the MusicLoader bringing the music, if any
        self._owed = 0.0                                     # frames owed to an offline pull
        self._mix: tuple[str, dict[str, float]] | None = None    # the music's state and levels last asked for
        self._swelled = -math.inf                            # when the music last swelled

    def feed(self, events: list[Event], world: World, now: float, listener=(0.0, 0.0),
             right=(1.0, 0.0)) -> None:
        """Play the sounds of one frame's events. listener: the point the camera looks at (x, z);
        right: the screen's right-hand direction on the plane."""
        died = any(e.kind in ("player_died", "player_swallowed") for e in events)
        groups: dict[str, list[Event]] = {}
        for e in events:
            name = cue_for(e)
            if name is None or (name == "player_hit" and died):    # the death sound covers its hit
                continue
            groups.setdefault(name, []).append(e)
            if e.kind == "wave_clear" and world.tuning.waves and \
                    waves.grows_after(int(e.value), world.tuning.hole_growth_scale):
                groups.setdefault("hole_grows", []).append(e)
        for name, group in groups.items():
            rule = RULES[name]
            if now - self.last.get(name, -math.inf) < rule.gap:
                continue
            self.last[name] = now
            louder = min(1.4, 1.0 + 0.15 * math.log2(len(group)))
            placed = sorted((self._place(e, rule, listener, right) for e in group), key=lambda p: -p[0])
            for level, pan in placed[:rule.per_frame]:
                self.mixer.play(name, self._variant(name), rule.gain * level * louder, pan, rule.delay, rule.voices)
            if name in SWELL_CUES and now - self._swelled >= SWELL_GAP:
                self._swelled = now
                self.mixer.play("swell", 0, MUSIC_PLAY * music.SWELL_LEVEL, 0.0, rule.delay, 1)

    def update(self, state: str, world: World, running: bool) -> None:
        """Set the beds and the music for this frame. running: the simulation is moving (not paused)."""
        t = world.tuning
        free = (t.rs / max(world.rs, 1e-3)) ** 0.5             # a bigger hole hums lower
        self.mixer.bed("drone", DRONE_LEVEL.get(state, 0.0), hum_rate(free), HUM_GLIDE)
        level, rate = 0.0, 1.0
        if state == PLAYING and running and world.player_alive:
            push = min(1.0, math.hypot(*world.thrust) / t.boost_thrust)
            level, rate = ENGINE_LEVEL * push ** 0.7, 1.0 + 0.25 * push
        self.mixer.bed("engine", level, rate)
        self._music(state, world)

    def _music(self, state: str, world: World) -> None:
        """Ask the deck for the mix this state wants, when it changes."""
        if self.music is not None:
            self.music.poll()
        elif not self.mixer.deck.loaded:
            return
        if state == TITLE:
            mix, level = music.TITLE_MIX, MUSIC_TITLE
        elif state == GAME_OVER:
            mix, level = music.GAME_OVER_MIX, MUSIC_PLAY
        else:
            mix, level = music.tier(world.director.wave), MUSIC_PLAY
            if state == PAUSED:
                level *= music.PAUSED_LEVEL
        levels = {name: level * v for name, v in mix.items()}
        if self._mix is None or levels != self._mix[1]:
            pausing = self._mix is not None and {state, self._mix[0]} == {PLAYING, PAUSED}
            self.mixer.deck.want(levels, PAUSE_FADE if pausing else music.MIX_FADE)
            self._mix = (state, levels)

    def ui(self, name: str) -> None:
        """A cue with no event behind it: start, pause, resume, select. "pause" first holds every
        cue still ringing or waiting, where it is (Mixer.hold), so the world's sounds stop with the
        world: the beam's warning stays in step with its sweep. "resume" lets them go on. The pause
        cue itself, and the pause screen's selects, start after the hold, so they play."""
        if name == "pause":
            self.mixer.hold()
        elif name == "resume":
            self.mixer.release()
        rule = RULES[name]
        self.mixer.play(name, self._variant(name), rule.gain, 0.0, rule.delay, rule.voices)

    def stop(self) -> None:
        """Fade out what the last run left ringing; the next run's first wave swells again."""
        self.mixer.stop()
        self._swelled = -math.inf

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        self.mixer.set_master(0.0 if self.muted else 1.0)
        return self.muted

    def set_volume(self, bus: str, level: float) -> None:
        """A volume slider's level, 0 to 1, when the player moves it (or the game starts with it
        saved). bus: the mixer's level it sets, "music" or "effects"; it gets the level on
        VOLUME_CURVE. Moving a slider unmutes."""
        level = min(max(float(level), 0.0), 1.0)
        self.mixer.set_level(bus, level ** VOLUME_CURVE)      # first: a wrong name fails before anything changes
        if self.muted:
            self.toggle_mute()

    def pull(self, dt: float) -> np.ndarray:
        """With no sound card: mix dt seconds' worth now (the smoke run does this every frame)."""
        self._owed += dt * SAMPLE_RATE
        frames = int(self._owed + 1e-6)           # 1/60 s can come out as 799.99999... frames
        self._owed -= frames
        return self.mixer.mix(frames)

    def close(self) -> None:
        if self.music is not None:
            self.music.close()
        if self.device is not None:
            self.device.close()
            self.device = None

    def _variant(self, name: str) -> int:
        return int(self.rng.integers(len(self.mixer.cues[name])))

    @staticmethod
    def _place(e: Event, rule: Rule, listener, right) -> tuple[float, float]:
        """(level, pan) for an event, from where it happened."""
        if rule.centred:
            return 1.0, 0.0
        dx, dz = e.x - listener[0], e.z - listener[1]
        pan = MAX_PAN * max(-1.0, min(1.0, (dx * right[0] + dz * right[1]) / PAN_SPAN))
        return 1.0 / (1.0 + (math.hypot(dx, dz) / FAR) ** 2), pan
