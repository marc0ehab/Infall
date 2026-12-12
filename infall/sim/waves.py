"""The wave director: what each wave sends in, when, and how big the hole is.

A wave is a threat budget spent on groups of enemies. Each group is one kind in one formation
(a ring, an arc, a pincer or a stream) and arrives a few seconds after the one before. New kinds
unlock as the waves go up, every fifth wave ends with brutes, and the waves never stop.

How World uses it, each step (only while Tuning.waves is on and the game isn't over):
- director.update(dt, enemies alive) returns the enemies to create this step;
- director.events says whether a wave started or was cleared during that update;
- the hole's size eases toward Tuning.rs x hole_growth(director.wave), so it grows between waves.

plan_wave(wave, rng, arena_radius) is the whole design of one wave, as (seconds after the wave
starts, SpawnOrder) pairs. The Director only plays that plan out and skips the waiting when the
arena is empty.

In the campaign (Director(campaign=True), from Tuning.campaign) the waves come in sectors
(sectors.py): a sector opens with its first wave's start, closes with its last wave's clear, and
the break after it is sectors.SECTOR_BREAK instead of INTERMISSION, and each wave's threat budget
follows a sawtooth by sector (budget_wave). Nothing else changes, so the campaign's first sector
plays exactly as the classic game's first waves.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import sectors
from .kinds import BRUTE, DART, DRONE, GIANT, GUNNER, ORBITER, SHADE

FIRST_INTERMISSION = 2.0    # seconds before wave 1
INTERMISSION = 3.0          # seconds between a wave being cleared and the next one starting
SPAWN_MARGIN = 4.0          # enemies appear this far outside the arena's wall (u)

# --- How a wave is built (everything that sets how the waves play is in this table) ---
BUDGET_FIRST = 6            # threat budget of wave 1
BUDGET_STEP = 4             # budget added per wave
BUDGET_SLACK = 2            # a wave spends between budget - slack and the budget
SECTOR_STEP_BACK = 2        # the campaign's sawtooth: each sector after the first takes its budget this
                            # many waves further back (budget_wave), so it starts where the sector before's
                            # fourth wave was. A proposal; 3 would leave Cadet's Giant no escort (0 is the
                            # classic budget)
COST = {DRONE: 1, DART: 2, GUNNER: 3, BRUTE: 8}      # threat each kind costs
UNLOCK = {DRONE: 1, DART: 2, GUNNER: 3, BRUTE: 5}    # first wave each kind can appear in
MIN_KINDS_FROM = 3          # from this wave on, a wave has at least two kinds
BRUTE_EVERY = 5             # every this many waves, w // BRUTE_EVERY brutes close the wave
MAX_ENEMIES = 60            # no wave sends more than this many
MAX_GROUP = 10              # most enemies in one group
GROUP_SIZE_BASE = 2         # a group holds up to GROUP_SIZE_BASE + wave enemies (so wave 1 is gentle)...
KIND_MAX_GROUP = {DRONE: 10, DART: 6, GUNNER: 5, BRUTE: 10}     # ...and up to this many of one kind
KIND_WEIGHT = {DRONE: 3.0, DART: 2.0, GUNNER: 1.5}    # how often each kind is picked for a group
FORMATION_WEIGHT = {                                  # how often each kind comes in each formation
    DRONE: {"ring": 2.0, "arc": 2.0, "pincer": 1.0, "stream": 3.0},
    DART: {"ring": 1.0, "arc": 2.0, "pincer": 3.0, "stream": 1.0},
    GUNNER: {"ring": 2.0, "arc": 3.0, "pincer": 1.0, "stream": 0.0},
    BRUTE: {"ring": 0.0, "arc": 2.0, "pincer": 1.0, "stream": 3.0},
    ORBITER: {"ring": 0.0, "arc": 1.0, "pincer": 0.0, "stream": 0.0},   # a boss comes alone
    GIANT: {"ring": 0.0, "arc": 1.0, "pincer": 0.0, "stream": 0.0},
    SHADE: {"ring": 0.0, "arc": 1.0, "pincer": 0.0, "stream": 0.0},
}
FIRST_GROUP_AT = 0.5        # seconds after the wave starts that its first group arrives
GROUP_GAP = (4.0, 7.0)      # seconds from one group's arrival to the next one's (random)
STREAM_GAP = 0.4            # seconds between enemies in a stream
ARC_SPAN_DEG = (60.0, 100.0)    # how wide an arc (or each arm of a pincer) is
NO_DEAD_AIR = 1.0           # with nothing alive, an order further away than this (s) is brought forward
HOLE_GROWTH_PER_WAVE = 0.12 # the hole's size grows by this x its starting size each wave...
HOLE_GROWTH_CAP = 2.5       # ...up to this x its starting size

FORMATIONS = ("ring", "arc", "pincer", "stream")


@dataclass(frozen=True)
class SpawnOrder:
    """One enemy for World to create: its kind (kinds.ENEMY_KINDS) and where (u)."""
    kind: int
    x: float
    z: float


@dataclass
class Group:
    """One kind of enemy arriving in one formation. `orders` holds (seconds after the wave starts, order)."""
    kind: int
    formation: str
    time: float
    orders: list[tuple[float, SpawnOrder]] = field(default_factory=list)


def hole_growth(wave: int, scale: float = 1.0) -> float:
    """How many times bigger the hole is during this wave than during wave 1 (so hole_growth(1)
    is 1). World multiplies the starting size, Tuning.rs, by it. It never shrinks as waves go up.
    scale (Tuning.hole_growth_scale) speeds up or slows down the growth; the cap stays."""
    return min(1.0 + HOLE_GROWTH_PER_WAVE * scale * (wave - 1), HOLE_GROWTH_CAP)


def grows_after(wave: int, scale: float = 1.0) -> bool:
    """Whether the hole grows in the break after this wave (it stops at HOLE_GROWTH_CAP)."""
    return hole_growth(wave + 1, scale) > hole_growth(wave, scale)


def budget_wave(wave: int) -> int:
    """The wave whose budget this wave of the campaign spends: SECTOR_STEP_BACK waves further back
    with each sector after the first. So a sector starts a little below where the last one ended
    and climbs past it. The shift stops growing after the campaign's last sector, so endless
    climbs on from there. Worked out from the wave alone, so World.digest needs nothing new."""
    return wave - SECTOR_STEP_BACK * (min(sectors.number_of(wave), len(sectors.SECTORS)) - 1)


def budget(wave: int, scale: float = 1.0, campaign: bool = False) -> int:
    """The threat a wave may spend: 6, 10, 14, ... times scale (Tuning.wave_size_scale), rounded.
    In the campaign it is the budget of budget_wave(wave): a sawtooth by sector."""
    w = budget_wave(wave) if campaign else wave
    return int(round((BUDGET_FIRST + BUDGET_STEP * (w - 1)) * scale))


def brute_count(wave: int) -> int:
    """Brutes in this wave: wave // 5 on every fifth wave, none otherwise."""
    return wave // BRUTE_EVERY if wave % BRUTE_EVERY == 0 else 0


def _pick(rng: np.random.Generator, items: list, weights: list[float]):
    p = np.asarray(weights, dtype=float)
    return items[int(rng.choice(len(items), p=p / p.sum()))]


def _angles(formation: str, n: int, rng: np.random.Generator) -> list[float]:
    """Where around the spawn circle each of n enemies of a group appears (radians)."""
    if formation == "ring":
        a0 = float(rng.uniform(0.0, 2.0 * math.pi))
        return [a0 + 2.0 * math.pi * i / n for i in range(n)]
    if formation == "stream":
        return [float(rng.uniform(0.0, 2.0 * math.pi))] * n

    def arc(count: int, centre: float) -> list[float]:
        span = math.radians(float(rng.uniform(*ARC_SPAN_DEG)))
        if count == 1:
            return [centre]
        return [centre - span / 2.0 + span * i / (count - 1) for i in range(count)]

    centre = float(rng.uniform(0.0, 2.0 * math.pi))
    if formation == "arc":
        return arc(n, centre)
    first = (n + 1) // 2    # a pincer: half on each side, the odd one out on the first
    return arc(first, centre) + (arc(n - first, centre + math.pi) if n > first else [])


def _group(kind: int, formation: str, n: int, time: float, rng: np.random.Generator, radius: float) -> Group:
    group = Group(kind, formation, time)
    for i, a in enumerate(_angles(formation, n, rng)):
        t = time + (STREAM_GAP * i if formation == "stream" else 0.0)
        group.orders.append((t, SpawnOrder(kind, radius * math.cos(a), radius * math.sin(a))))
    return group


def plan_groups(wave: int, rng: np.random.Generator, arena_radius: float, size: float = 1.0,
                gap: float = 1.0, boss: int | None = None, campaign: bool = False) -> list[Group]:
    """The wave's groups in the order they arrive. plan_wave flattens this. size and gap are the
    difficulty's Tuning.wave_size_scale and group_gap_scale. boss (the campaign's, at a sector's
    last wave: sectors.boss_of) comes last, alone, in the brutes' place and with their share of
    the budget, so the rest of the wave is as it would have been. campaign takes the budget on
    the campaign's sawtooth (budget_wave); the kinds, group sizes and brutes still follow the wave."""
    radius = arena_radius + SPAWN_MARGIN
    nb = brute_count(wave)
    # Spend the budget (a little under it, on purpose) on groups of the unlocked kinds.
    left = budget(wave, size, campaign) - int(rng.integers(0, BUDGET_SLACK + 1)) - COST[BRUTE] * nb
    slots = MAX_ENEMIES - (max(nb, 1) if boss is not None else nb)   # the same picks as with the brutes
    kinds = [k for k in (DRONE, DART, GUNNER) if UNLOCK[k] <= wave]
    two_kinds = wave >= MIN_KINDS_FROM and len(kinds) >= 2
    size_cap = GROUP_SIZE_BASE + wave
    picks: list[tuple[int, int]] = []     # (kind, how many)
    while left > 0 and slots > 0:
        n_done = len(picks)
        # The second group must differ from the first, so keep room (3) for it after the first.
        reserve = 3 if (two_kinds and n_done == 0) else 0
        allowed = [k for k in kinds if COST[k] <= left - reserve]
        if two_kinds and n_done == 1:
            allowed = [k for k in allowed if k != picks[0][0]]
        if not allowed:                   # only when the cap has squeezed the budget; spend it on drones
            allowed = [DRONE]
        kind = _pick(rng, allowed, [KIND_WEIGHT[k] for k in allowed])
        hi = max(1, min(size_cap, KIND_MAX_GROUP[kind], MAX_GROUP, (left - reserve) // COST[kind], slots))
        n = int(rng.integers(max(1, (hi + 1) // 2), hi + 1))
        if left - n * COST[kind] > 3 * (slots - n):
            # Too many cheap enemies would leave no room under the cap for the rest of the budget:
            # use the dearest kind there is instead.
            kind = max((k for k in allowed), key=lambda k: COST[k])
            n = max(1, min(size_cap, KIND_MAX_GROUP[kind], MAX_GROUP, (left - reserve) // COST[kind], slots))
        picks.append((kind, n))
        left -= n * COST[kind]
        slots -= n
    closers = ([(boss, 1)] if boss is not None else
               [(BRUTE, min(MAX_GROUP, nb - i)) for i in range(0, nb, MAX_GROUP)])
    groups: list[Group] = []
    t = FIRST_GROUP_AT
    for kind, n in picks + closers:
        if groups:
            t += float(rng.uniform(*GROUP_GAP)) * gap
        formations = list(FORMATIONS)
        formation = _pick(rng, formations, [FORMATION_WEIGHT[kind][f] for f in formations])
        groups.append(_group(kind, formation, n, t, rng, radius))
    return groups


def plan_wave(wave: int, rng: np.random.Generator, arena_radius: float, size: float = 1.0,
              gap: float = 1.0, boss: int | None = None, campaign: bool = False) -> list[tuple[float, SpawnOrder]]:
    """Every enemy of the wave as (seconds after the wave starts, order), sorted by time."""
    orders = [o for g in plan_groups(wave, rng, arena_radius, size, gap, boss, campaign) for o in g.orders]
    orders.sort(key=lambda o: o[0])
    return orders


class Director:
    """Runs the waves: an intermission, then the wave's enemies arrive over time, and the wave
    is cleared once all of them have arrived and none is left. Then the next intermission.

    campaign: the waves come in sectors (sectors.py), with ("sector_start", n) just before a
    sector's first ("wave_start", wave), ("sector_clear", n) just after its last ("wave_clear",
    wave), and a longer break between sectors. n is the run's sector number.

    open_sector: the first wave opens its sector even when it is not the sector's first (a run
    started at a boss, Tuning.start_at_boss), so the sector's hazard is laid out all the same."""

    def __init__(self, rng: np.random.Generator, arena_radius: float, first_wave: int = 1,
                 size: float = 1.0, gap: float = 1.0, campaign: bool = False, open_sector: bool = False):
        self.rng = rng                       # the world's play generator: the only randomness allowed
        self.arena_radius = arena_radius
        self.size, self.gap = size, gap      # the difficulty's wave_size_scale and group_gap_scale
        self.campaign = campaign
        self.wave = first_wave               # the wave being fought, or the next one during an intermission
        self.state = "intermission"          # or "fighting"
        self.timer = FIRST_INTERMISSION      # seconds left in the intermission
        self.clock = 0.0                     # seconds since the current wave started
        self.events: list[tuple[str, int]] = []   # the last update's (kind, wave or sector number); kinds above
        self._queue: list[tuple[float, SpawnOrder]] = []
        self._open = open_sector             # the next wave opens its sector, wherever in the sector it falls

    @property
    def pending(self) -> int:
        """Enemies of the current wave that haven't been sent in yet."""
        return len(self._queue)

    def update(self, dt: float, enemies_alive: int, hold: bool = False) -> list[SpawnOrder]:
        """Advance by dt seconds. enemies_alive is how many enemies are in the world now. hold keeps
        an intermission from ending (the campaign's upgrade pick between sectors); its timer
        still runs down, and the next wave starts in the first update without hold after that."""
        self.events = []
        out: list[SpawnOrder] = []
        if self.state == "intermission":
            self.timer -= dt
            if self.timer > 0.0 or hold:
                return out
            self.state, self.clock = "fighting", 0.0
            boss = sectors.boss_of(self.wave) if self.campaign else None
            self._queue = plan_wave(self.wave, self.rng, self.arena_radius, self.size, self.gap, boss,
                                    self.campaign)
            if self.campaign and (sectors.wave_in_sector(self.wave) == 1 or self._open):
                self.events.append(("sector_start", sectors.number_of(self.wave)))
            self._open = False
            self.events.append(("wave_start", self.wave))
        self.clock += dt
        if self._queue and enemies_alive == 0 and self._queue[0][0] - self.clock > NO_DEAD_AIR:
            # Nothing to fight and nothing coming soon: bring the rest forward, keeping their spacing.
            skip = self._queue[0][0] - self.clock
            self._queue = [(t - skip, o) for t, o in self._queue]
        while self._queue and self._queue[0][0] <= self.clock:
            out.append(self._queue.pop(0)[1])
        if not self._queue and not out and enemies_alive == 0:
            self.events.append(("wave_clear", self.wave))
            pause = INTERMISSION
            if self.campaign and sectors.closes_sector(self.wave):
                self.events.append(("sector_clear", sectors.number_of(self.wave)))
                pause = sectors.SECTOR_BREAK
            self.wave += 1
            self.state, self.timer = "intermission", pause
        return out
