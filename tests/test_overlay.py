"""The how-it-works overlay (infall/overlay.py, Game's keys for it in app.py, and the marker search
beside pick in render/camera.py): its pages cover the README, fit the panel, open at what is on
screen, find their markers through the lens, and change nothing in the game."""
from __future__ import annotations

import contextlib
import dataclasses
import io
import math
import pathlib
import types
import unittest
from unittest import mock

import glfw
import numpy as np

from infall import app, overlay, screens
from infall.input import devices
from infall.render import camera, font, hud
from infall.render.camera import CameraRig, find_pixel, fixed_view, pick, pixel_to_ndc
from infall.render.moments import Moments
from infall.sim import beam as sim_beam
from infall.sim.actions import Actions
from infall.sim.autopilot import autopilot
from infall.sim.kinds import GIANT, ORBITER, SHADE
from infall.sim.tuning import Tuning
from infall.sim.weapons import LANCE, PULSE
from infall.sim.world import World

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"
SIZES = ((1280, 720), (1920, 1080), (2560, 1440))
FRAME = 1.0 / 60.0


def how_it_works_headings() -> list[str]:
    """The ### headings under the README's "## How it works", in order."""
    out, inside = [], False
    for line in README.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = line.strip() == "## How it works"
        elif inside and line.startswith("### "):
            out.append(line[4:].strip())
    return out


def quiet_frame(world: World, view=None, width: int = 1920, height: int = 1080, **kw) -> overlay.Frame:
    """A Frame of this world with nothing happening on the disk, from a camera over the ship's side."""
    view = view if view is not None else fixed_view(0.0, 14.0, 70.0, 45.0)
    return overlay.Frame(world=world, alpha=1.0, uniforms=Moments().uniforms(0.0, world.rs), view=view,
                         width=width, height=height, **kw)


def stepped(world: World, until, steps: int = 6000) -> World:
    for _ in range(steps):
        if until(world):
            return world
        world.step(autopilot(world))
    raise AssertionError("the world never got there")


# ------------------------------------------------------------------ a Game with stand-ins
class StubDevices:
    """Input a test sets by hand, for Game.frame to poll."""
    def __init__(self, window):
        self.raw = devices.RawInput()

    def poll(self) -> devices.RawInput:
        return self.raw


def stub_renderer(width: int, height: int, plane_size: int = 0):
    return types.SimpleNamespace(width=width, height=height, aspect=width / height, bloom_on=True, debug=0,
                                 half_res=False, window_to_image=lambda window, x, y: (x, y))


def stub_game(start_state: str = screens.PLAYING, **kwargs) -> app.Game:
    """A whole Game, with stand-ins for its renderer and its input: no window, no GPU, no sound."""
    with mock.patch.object(app, "Renderer", stub_renderer), mock.patch.object(app, "Devices", StubDevices):
        return app.Game(None, 1280, 720, start_state=start_state, settings_path=None, **kwargs)


def press(g: app.Game, **held) -> None:
    """One frame with these held (devices.RawInput's fields), then one with nothing held."""
    g.devices.raw = devices.RawInput(**held)
    g.frame(FRAME, draw=False)
    g.devices.raw = devices.RawInput()
    g.frame(FRAME, draw=False)


def key(g: app.Game, k: int) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        g.on_key(k)


class Coverage(unittest.TestCase):
    def test_every_section_of_how_it_works_has_a_page(self):
        headings = how_it_works_headings()
        self.assertIn("The black hole", headings)
        covered = {s for p in overlay.PAGES for s in p.sections}
        self.assertEqual([h for h in headings if h not in covered], [])

    def test_every_heading_a_page_names_is_in_the_readme(self):
        headings = set(how_it_works_headings())
        for p in overlay.PAGES:
            for s in p.sections:
                self.assertIn(s, headings, p.key)

    def test_the_overlay_has_its_own_section_and_the_last_page(self):
        headings = how_it_works_headings()
        self.assertEqual(headings[-1], "The how-it-works overlay")
        self.assertEqual(overlay.PAGES[-1].sections, ("The how-it-works overlay",))

    def test_the_plans_pages_in_its_order(self):
        self.assertEqual(len(overlay.PAGES), 24)
        self.assertEqual([p.name for p in overlay.PAGES[:3]], ["BENT LIGHT", "THE DISK AND ITS FLARES", "THE DEEP SKY"])
        self.assertEqual(len(set(overlay.KEYS)), len(overlay.KEYS))

    def test_pages_are_short_capitals_in_the_font(self):
        for p in overlay.PAGES:
            self.assertTrue(3 <= len(p.lines) <= overlay.MOST_LINES, p.key)
            for text in (p.name,) + p.lines:
                self.assertEqual(text, text.upper(), text)
                self.assertEqual([c for c in text if c not in font.GLYPHS], [], text)
            for pin in p.pins:
                self.assertIn(pin, overlay.PIN_TARGETS, p.key)
            for name in p.show:
                self.assertIn(name, overlay.Switches._fields, p.key)


class Fit(unittest.TestCase):
    def test_every_line_fits_the_panel(self):
        for w, h in SIZES:
            s = h / 1080.0
            room = overlay.text_width(w, h)
            opened = overlay.Switches(False, False, True, 0, False)
            for p in overlay.PAGES:
                for text, size in [(p.name, overlay.NAME_SIZE)] + [(line, overlay.LINE_SIZE) for line in p.lines]:
                    self.assertLessEqual(font.measure(text, size * s), room, f"{text} at {w}x{h}")
                for gamepad in (False, True):
                    self.assertLessEqual(font.measure(overlay.keys_line(p, gamepad), overlay.KEYS_SIZE * s), room)
                if p.show:
                    line = "SHOW ME     " + "     ".join(label for label, _ in overlay.show_parts(p, opened, opened))
                    self.assertLessEqual(font.measure(line, overlay.KEYS_SIZE * s), room, p.key)

    def test_the_panel_is_inside_the_frame_and_clear_of_the_hud(self):
        world = World(seed=1, tuning=Tuning(lives=12))
        world.give_weapon(LANCE)
        for w, h in SIZES:
            left, top, right, bottom = overlay.panel_box(w, h)
            self.assertLess(right, 0.4 * w)                     # the frame's middle stays clear
            for i in range(len(overlay.PAGES)):
                o = overlay.Overlay(i, overlay.Switches(False, False, True, 0, False))
                rows = overlay.rows(o, o.opened, i % 2 == 1, [], w, h)
                self.assertTrue(np.isfinite(rows).all())
                for x, y in ((rows[:, 0], rows[:, 1]), (rows[:, 2], rows[:, 3])):
                    self.assertTrue(((x >= left) & (x <= right) & (y >= top) & (y <= bottom)).all(), f"page {i}")
            play = screens.play_hud(world, 9_999_999, "orbital", w, h, 0.0)
            reach = play[:, 4:5] + 1.0
            for x0, y0, x1, y1 in ((play[:, 0], play[:, 1], play[:, 2], play[:, 3]),):
                clear = ((np.maximum(x0, x1) + reach[:, 0] < left) | (np.minimum(x0, x1) - reach[:, 0] > right)
                         | (np.maximum(y0, y1) + reach[:, 0] < top) | (np.minimum(y0, y1) - reach[:, 0] > bottom))
                self.assertTrue(clear.all(), f"the play HUD reaches under the panel at {w}x{h}")

    def test_the_pause_screen_names_the_key(self):
        self.assertIn("I HOW IT WORKS", screens.PAUSE_CONTROLS)
        self.assertIn(screens.WEAPON_CONTROL, screens.PAUSE_CONTROLS)
        world = World(seed=1)
        for w, h in SIZES:
            rows = screens.pause_hud(world, 0, "orbital", "north", (50.0, 30.0), w, h, 0.0, "MANTA")
            self.assertTrue((rows[:, [0, 2]] >= 0).all() and (rows[:, [0, 2]] <= w).all(), f"{w}x{h}")

    def test_the_pause_screens_own_text_gives_way(self):
        world = World(seed=1)
        play = screens.play_hud(world, 0, "orbital", 1920, 1080, 0.0)
        under = screens.pause_hud(world, 0, "orbital", "north", (50.0, 30.0), 1920, 1080, 0.0, overlay=True)
        np.testing.assert_array_equal(under, play)
        self.assertGreater(len(screens.pause_hud(world, 0, "orbital", "north", (50.0, 30.0), 1920, 1080, 0.0)),
                           len(play))

    def test_the_score_and_meter_pins_sit_on_what_the_hud_draws(self):
        world = World(seed=1)
        world.give_weapon(PULSE)
        for w, h in SIZES:
            for score in (0, 7, 12_345, 9_876_543):
                drawn = screens.cat(screens._score_block(world, score, w, h))
                s = h / 1080.0
                number = hud.text(f"{score:,}", screens.MARGIN * s, (screens.MARGIN + 26) * s, screens.NUMBER * s,
                                  screens.WHITE)
                at = {tuple(r) for r in number[:, :4].round(3)}
                strokes = drawn[np.array([tuple(r) in at for r in drawn[:, :4].round(3)])]
                self.assertEqual(len(strokes), len(number))
                left, top, right, bottom = overlay.score_box(score, w, h)
                self.assertTrue((np.minimum(strokes[:, 0], strokes[:, 2]) >= left).all()
                                and (np.maximum(strokes[:, 0], strokes[:, 2]) <= right).all()
                                and (np.minimum(strokes[:, 1], strokes[:, 3]) >= top).all()
                                and (np.maximum(strokes[:, 1], strokes[:, 3]) <= bottom).all(), f"{score} at {w}x{h}")
            meter = screens.cat(screens.weapon_meter(world, w, h))
            left, top, right, bottom = overlay.meter_box(world, w, h)
            self.assertTrue((meter[:, [0, 2]] >= left).all() and (meter[:, [0, 2]] <= right).all()
                            and (meter[:, [1, 3]] >= top).all() and (meter[:, [1, 3]] <= bottom).all())
            # Each marker's ring sits just right of its thing, half way down it: over the thing's
            # bright strokes it wouldn't show
            frame = quiet_frame(world, width=w, height=h, score=12_345)
            for pin, box in (("score", overlay.score_box(12_345, w, h)), ("meter", (left, top, right, bottom))):
                px, py = overlay.PIN_TARGETS[pin](frame).points[0]
                ring = overlay.MARK_RING * h / 1080.0
                self.assertGreater(px - ring, box[2], pin)
                self.assertLess(px - ring - box[2], 0.02 * h, pin)
                self.assertTrue(box[1] <= py <= box[3], pin)
        self.assertIsNone(overlay.meter_box(World(seed=1), 1920, 1080))


class Keys(unittest.TestCase):
    def test_opening_in_play_pauses_and_closing_leaves_it_paused(self):
        for open_key in (glfw.KEY_I, glfw.KEY_TAB):
            g = stub_game()
            key(g, open_key)
            self.assertEqual(g.state, screens.PAUSED)
            self.assertIsNotNone(g.overlay)
            key(g, open_key)
            self.assertEqual((g.state, g.overlay), (screens.PAUSED, None))
            key(g, glfw.KEY_I)                                    # from the pause screen too
            self.assertIsNotNone(g.overlay)
            key(g, glfw.KEY_ESCAPE)
            self.assertEqual((g.state, g.overlay), (screens.PAUSED, None))

    def test_the_pads_back_opens_and_closes_it(self):
        g = stub_game()
        g.devices.raw = devices.RawInput(back=True, gamepad=True)       # held: one press, not one a frame
        for _ in range(5):
            g.frame(FRAME, draw=False)
        self.assertEqual(g.state, screens.PAUSED)
        self.assertIsNotNone(g.overlay)
        self.assertTrue(g.pad_last)                              # so the panel names the pad's buttons
        self.assertIn("BACK CLOSE", overlay.keys_line(overlay.PAGES[0], g.pad_last))
        g.devices.raw = devices.RawInput(gamepad=True)
        g.frame(FRAME, draw=False)
        press(g, back=True, gamepad=True)
        self.assertEqual((g.state, g.overlay), (screens.PAUSED, None))

    def test_the_pad_reads_back_and_a_as_its_own(self):
        """devices.poll: Back and A are read from the pad, and say the pad is in use."""
        class Pad:
            def __init__(self, button):
                buttons = [0] * 15
                buttons[button] = 1
                self.state = types.SimpleNamespace(buttons=buttons, axes=[0.0, 0.0, 0.0, 0.0, -1.0, -1.0])

            def __getattr__(self, name):
                return getattr(glfw, name)

            def get_key(self, window, k):
                return glfw.RELEASE

            def get_mouse_button(self, window, b):
                return glfw.RELEASE

            def get_cursor_pos(self, window):
                return (100.0, 100.0)

            def joystick_is_gamepad(self, jid):
                return jid == glfw.JOYSTICK_1

            def get_gamepad_state(self, jid):
                return self.state

        for button, field in ((glfw.GAMEPAD_BUTTON_BACK, "back"), (glfw.GAMEPAD_BUTTON_A, "confirm")):
            with mock.patch.object(devices, "glfw", Pad(button)):
                raw = devices.Devices(None).poll()
            self.assertTrue(getattr(raw, field))
            self.assertTrue(raw.gamepad)
            self.assertEqual((raw.fire, raw.start, raw.weapon), (False, False, False))
            self.assertFalse(raw.confirm if field == "back" else raw.back)

    def test_it_doesnt_open_on_the_title_the_pick_screen_or_game_over(self):
        g = stub_game(start_state=screens.TITLE)
        key(g, glfw.KEY_I)
        press(g, back=True)
        self.assertEqual((g.state, g.overlay), (screens.TITLE, None))
        g = stub_game()
        g.world.offers, g.offered_at = (PULSE, LANCE), g.clock - 10.0
        self.assertTrue(g.pick_open())
        key(g, glfw.KEY_TAB)
        self.assertEqual((g.state, g.overlay), (screens.PLAYING, None))
        g = stub_game()
        g.set_state(screens.GAME_OVER)
        key(g, glfw.KEY_I)
        self.assertEqual((g.state, g.overlay), (screens.GAME_OVER, None))

    def test_arrows_turn_pages_round_and_move_no_slider(self):
        g = stub_game()
        key(g, glfw.KEY_I)
        g.overlay.page = 0
        volumes, row = list(g.hangar.volumes), g.pause_row
        press(g, move=(1.0, 0.0))
        self.assertEqual(g.overlay.page, 1)
        press(g, move=(-1.0, 0.0))
        press(g, move=(-1.0, 0.0))
        self.assertEqual(g.overlay.page, len(overlay.PAGES) - 1)
        press(g, move=(0.0, 1.0))                                # up and down choose no slider
        press(g, move=(0.0, -1.0))
        self.assertEqual((list(g.hangar.volumes), g.pause_row, g.overlay.page), (volumes, row, len(overlay.PAGES) - 1))

    def test_the_mouse_moves_and_chooses_no_slider(self):
        g = stub_game()
        key(g, glfw.KEY_I)
        volumes, row = list(g.hangar.volumes), g.pause_row
        for sl in screens.pause_sliders(g.renderer.width, g.renderer.height):
            for at in ((sl.left_x, sl.middle), (sl.right_x, sl.middle), (0.5 * (sl.left + sl.right), sl.middle)):
                g.devices.raw = devices.RawInput(cursor=at, click=True)
                g.frame(FRAME, draw=False)
                g.devices.raw = devices.RawInput(cursor=(sl.left, sl.middle), click=True)    # dragged to the far end
                g.frame(FRAME, draw=False)
                g.devices.raw = devices.RawInput(cursor=at)
                g.frame(FRAME, draw=False)
        self.assertEqual((list(g.hangar.volumes), g.pause_row, g.dragging), (volumes, row, None))
        self.assertIsNotNone(g.overlay)

    def test_show_me_steps_through_the_pages_switches(self):
        g = stub_game()
        key(g, glfw.KEY_I)
        g.overlay.page = overlay.page_index("bent_light")
        key(g, glfw.KEY_SPACE)
        self.assertEqual((g.show_grid, g.renderer.half_res), (True, False))
        key(g, glfw.KEY_ENTER)
        self.assertEqual((g.show_grid, g.renderer.half_res), (False, True))
        press(g, confirm=True, gamepad=True)
        self.assertEqual((g.show_grid, g.renderer.half_res), (False, False))
        g.overlay.page = overlay.page_index("finish")
        key(g, glfw.KEY_SPACE)
        self.assertFalse(g.renderer.bloom_on)                    # bloom is on to start with: show me turns it off
        press(g, move=(1.0, 0.0))                                # a turn of the page puts it back
        self.assertTrue(g.renderer.bloom_on)
        g.overlay.page = overlay.page_index("lens")
        key(g, glfw.KEY_SPACE)
        self.assertEqual(g.renderer.debug, 1)
        g.overlay.page = overlay.page_index("sky")               # a page without one: a press does nothing
        before = g.switches()
        key(g, glfw.KEY_SPACE)
        self.assertEqual(g.switches(), before)

    def test_show_me_follows_the_grey_box_keys(self):
        g = stub_game()
        key(g, glfw.KEY_I)
        g.overlay.page = overlay.page_index("bent_light")
        key(g, glfw.KEY_G)                                       # the grid by hand: the first step is on
        key(g, glfw.KEY_SPACE)                                   # so a press goes on to the second
        self.assertEqual((g.show_grid, g.renderer.half_res), (False, True))
        key(g, glfw.KEY_G)                                       # both by hand: the later one counts
        key(g, glfw.KEY_SPACE)
        self.assertEqual((g.show_grid, g.renderer.half_res), (False, False))

    def test_every_way_out_puts_every_switch_back(self):
        ways = {"same key": lambda g: key(g, glfw.KEY_I), "Tab": lambda g: key(g, glfw.KEY_TAB),
                "Esc": lambda g: key(g, glfw.KEY_ESCAPE), "P": lambda g: key(g, glfw.KEY_P),
                "Q": lambda g: key(g, glfw.KEY_Q), "pad Back": lambda g: press(g, back=True),
                "pad Start": lambda g: press(g, start=True)}
        for name, way in ways.items():
            g = stub_game()
            g.renderer.half_res = True                           # not every switch starts at its default
            before = g.switches()
            key(g, glfw.KEY_I)
            g.overlay.page = overlay.page_index("bent_light")
            key(g, glfw.KEY_SPACE)                               # show me on
            for k in (glfw.KEY_R, glfw.KEY_B, glfw.KEY_C):       # and the other switches by hand
                key(g, k)
            self.assertNotEqual(g.switches(), before)
            way(g)
            self.assertIsNone(g.overlay, name)
            self.assertEqual(g.switches(), before, name)
            expected = {"P": screens.PLAYING, "Q": screens.TITLE, "pad Start": screens.PLAYING}.get(name, screens.PAUSED)
            self.assertEqual(g.state, expected, name)

    def test_its_keys_do_nothing_when_it_is_closed(self):
        g = stub_game()
        g.set_state(screens.PAUSED)
        before = g.switches()
        key(g, glfw.KEY_SPACE)
        press(g, confirm=True)
        self.assertEqual((g.switches(), g.state), (before, screens.PAUSED))

    def test_help_and_the_controls_name_it(self):
        self.assertIn("Tab", app.HELP)
        self.assertIn("gamepad Back", app.HELP)


class Order(unittest.TestCase):
    def opens_at(self, world: World, uniforms=None) -> str:
        frame = quiet_frame(world)
        if uniforms is not None:
            frame.uniforms = uniforms
        return overlay.KEYS[overlay.opening_page(frame)]

    def test_a_plain_run_opens_at_bent_light(self):
        self.assertEqual(self.opens_at(World(seed=1)), "bent_light")

    def test_a_weapon_taken_then_a_hazard_then_a_boss(self):
        w = stepped(World(seed=1, tuning=Tuning(start_sector=2, invincible=True)), lambda w: w.rocks.count() > 0)
        w.give_weapon(PULSE)
        self.assertEqual(self.opens_at(w), "belt")               # the hazard before the weapon
        w.rocks.kill(w.rocks.live())
        self.assertEqual(self.opens_at(w), "weapons")
        for kind, page in ((ORBITER, "orbit"), (SHADE, "shadow"), (GIANT, "tides")):
            k = w.spawn_enemy(kind, 30.0, 0.0)
            self.assertEqual(self.opens_at(w), page)
            w.enemies.kill(np.array([k]))

    def test_the_lance_in_frame_and_the_shock_wave_come_first(self):
        w = World(seed=1, tuning=Tuning(invincible=True))
        w.spawn_enemy(ORBITER, 30.0, 0.0)
        w.give_weapon(LANCE)
        w.step(Actions(weapon=True, aim=(0.0, -1.0)))
        self.assertGreater(len(w.lance_points), 1)
        self.assertEqual(self.opens_at(w), "weapons")
        w = World(seed=1, tuning=Tuning(invincible=True))
        w.spawn_enemy(ORBITER, 30.0, 0.0)
        w.give_weapon(PULSE)
        w.step(Actions(weapon=True))
        m = Moments()
        m.feed(w.events, 0.0, w)
        self.assertEqual(self.opens_at(w, m.uniforms(0.1, w.rs)), "shock")
        self.assertEqual(self.opens_at(w, m.uniforms(5.0, w.rs)), "orbit")      # once its front has gone

    def test_the_beam_in_its_sweep_and_the_companion(self):
        w = stepped(World(seed=1, tuning=Tuning(start_sector=3, invincible=True)),
                    lambda w: w.beam.phase == sim_beam.SWEEP)
        w.enemies.kill(w.enemies.live())
        self.assertEqual(self.opens_at(w), "beam")
        w.beam.phase = sim_beam.WARN                             # warning only: not in its sweep
        self.assertEqual(self.opens_at(w), "bent_light")
        w = stepped(World(seed=1, tuning=Tuning(start_sector=4, invincible=True)), lambda w: w.second is not None)
        w.enemies.kill(w.enemies.live())
        self.assertEqual(self.opens_at(w), "two_holes")


class Markers(unittest.TestCase):
    VIEWS = {"far": fixed_view(0.0, 20.0, 80.0, 50.0), "near": fixed_view(0.0, 8.0, 62.0, 30.0),
             "off to one side": fixed_view(15.0, 10.0, 70.0, 40.0)}

    def landing(self, view, px, py, w, h, rs, companion=None):
        hit = pick(view, *pixel_to_ndc(px, py, w, h), w / h, rs, companion)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], "lens")
        return hit[1], hit[2]

    def test_a_marker_lands_within_a_pixel_where_pick_gives_the_point_back(self):
        """Reading of "within a pixel": the found pixel's pick lands within camera.SEARCH_LANDS of
        the point, and pick's own slopes there put the pixel that lands exactly on it less than
        0.05 px away."""
        for rs in (1.0, 2.5):
            for name, view in self.VIEWS.items():
                for w, h in ((1920, 1080), (1280, 720)):
                    for x, z in ((25.0, -20.0), (-35.0, 30.0), (10.0, 12.0), (-6.0 * rs, -7.0 * rs), (40.0, 5.0)):
                        p = find_pixel(view, x, z, w, h, rs)
                        self.assertIsNotNone(p, f"{name} r_s {rs}: ({x}, {z})")
                        lx, lz = self.landing(view, *p, w, h, rs)
                        miss = (lx - x, lz - z)
                        self.assertLess(math.hypot(*miss), camera.SEARCH_LANDS)
                        e = 0.25                                 # px: pick's slopes, to turn the miss into pixels
                        ax = np.subtract(self.landing(view, p[0] + e, p[1], w, h, rs), (lx, lz)) / e
                        ay = np.subtract(self.landing(view, p[0], p[1] + e, w, h, rs), (lx, lz)) / e
                        off = np.linalg.solve(np.column_stack((ax, ay)), miss)
                        self.assertLess(float(np.hypot(*off)), 0.05, f"{name} r_s {rs}: ({x}, {z}) at {w}x{h}")

    def test_far_out_the_lens_moves_it_a_little_and_outward(self):
        view, w, h = self.VIEWS["far"], 1920, 1080
        c = camera.ndc_to_pixel(*view.project(0.0, 0.0, w / h), w, h)
        for x, z in ((45.0, 30.0), (-40.0, -20.0), (30.0, 50.0)):
            p = find_pixel(view, x, z, w, h, 1.0)
            s = camera.ndc_to_pixel(*view.project(x, z, w / h), w, h)
            self.assertLess(math.hypot(p[0] - s[0], p[1] - s[1]), 0.02 * h)
            self.assertGreater(math.hypot(p[0] - c[0], p[1] - c[1]), math.hypot(s[0] - c[0], s[1] - c[1]))

    def test_near_the_shadow_it_finds_the_main_image_or_none(self):
        for rs in (1.0, 2.5):
            for name, view in self.VIEWS.items():
                w, h = 1920, 1080
                c = camera.ndc_to_pixel(*view.project(0.0, 0.0, w / h), w, h)
                for r in (1.6, 2.0, 2.6, 3.5):
                    for deg in range(0, 360, 30):
                        x, z = r * rs * math.cos(math.radians(deg)), r * rs * math.sin(math.radians(deg))
                        s = camera.ndc_to_pixel(*view.project(x, z, w / h), w, h)
                        p = find_pixel(view, x, z, w, h, rs)
                        if p is None:
                            continue
                        lx, lz = self.landing(view, *p, w, h, rs)
                        self.assertLess(math.hypot(lx - x, lz - z), camera.SEARCH_LANDS)
                        self.assertGreater((p[0] - c[0]) * (s[0] - c[0]) + (p[1] - c[1]) * (s[1] - c[1]), 0.0,
                                           f"{name}: the image on the far side of the hole")
                        self.assertGreaterEqual(math.hypot(p[0] - c[0], p[1] - c[1]) + 0.5,
                                                math.hypot(s[0] - c[0], s[1] - c[1]),
                                                "the lens moves the main image out from the hole")
                self.assertIsNone(find_pixel(view, 0.3 * rs, 0.2 * rs, w, h, rs))      # inside the horizon

    def test_the_ring_sits_where_the_shadow_ends(self):
        """Straight up the frame from the hole's centre, the found pixel's ray is the first that no
        longer falls in; a pixel further in falls in. One hole, and two."""
        w, h = 1920, 1080
        for companion in (None, (40.0, -15.0, 1.0)):
            for name, view in self.VIEWS.items():
                for rs in (1.0, 2.5):
                    p = camera.shadow_edge(view, w, h, rs, companion=companion)
                    self.assertFalse(camera.falls_in(view, *pixel_to_ndc(*p, w, h), w / h, rs, companion), name)
                    self.assertTrue(camera.falls_in(view, *pixel_to_ndc(p[0], p[1] + 0.2, w, h), w / h, rs, companion),
                                    name)
                    c = camera.ndc_to_pixel(*view.project(0.0, 0.0, w / h), w, h)
                    seen = math.atan((c[1] - p[1]) * 2.0 * view.tan_half_fov / h)       # its angle from the centre
                    far = float(np.linalg.norm(np.array(view.pos))) / rs
                    self.assertAlmostEqual(seen, math.asin(camera.RING_IMPACT / far), delta=0.08 * seen, msg=name)

    def test_the_companion_is_marked_on_its_own_shadow(self):
        """Once it has eased in to its full size. While it is still a speck, no pixel's ray falls
        into it, and it gets no marker."""
        w = stepped(World(seed=1, tuning=Tuning(start_sector=4, invincible=True)), lambda w: w.second is not None)
        from infall.render import scene
        comp = scene.companion_at(w, 1.0)
        frame = quiet_frame(w, fixed_view(comp[0] * 0.6, comp[1] * 0.6 + 10.0, 75.0, 45.0), companion=comp)
        self.assertIsNone(overlay.find_mark(overlay.Target("companion", ((comp[0], comp[1]),)), frame))
        stepped(w, lambda w: w.companion.strength >= 1.0)
        comp = scene.companion_at(w, 1.0)
        for view in (fixed_view(comp[0] * 0.6, comp[1] * 0.6 + 10.0, 75.0, 45.0),
                     fixed_view(comp[0] * 0.5, comp[1] * 0.5, 90.0, 60.0)):
            frame = quiet_frame(w, view, companion=comp)
            p = overlay.find_mark(overlay.Target("companion", ((comp[0], comp[1]),)), frame)
            self.assertIsNotNone(p)
            self.assertTrue(overlay._swallowed_by_companion(frame, *p))

    def test_nothing_nearer_the_hole_than_mark_inner_is_marked(self):
        """A place nearer than MARK_INNER r_s gets no marker, even where the search alone would
        find one, and the target's next place is tried. The shock wave's pin keeps only the places
        SHOCK_INNER r_s out or more, the nearest first."""
        world = World(seed=1)
        rs = world.rs
        frame = quiet_frame(world, self.VIEWS["near"])
        found_anyway = 0
        for deg in range(0, 360, 30):
            inner = (1.55 * rs * math.cos(math.radians(deg)), 1.55 * rs * math.sin(math.radians(deg)))
            found_anyway += find_pixel(frame.view, *inner, 1920, 1080, rs) is not None
            self.assertIsNone(overlay.find_mark(overlay.Target("plane", (inner,)), frame))
        self.assertGreater(found_anyway, 0)
        outer = (-6.0 * rs, -7.0 * rs)
        p = overlay.find_mark(overlay.Target("plane", ((1.2 * rs, 0.5 * rs), outer)), frame)
        lx, lz = self.landing(frame.view, *p, 1920, 1080, rs)
        self.assertLess(math.hypot(lx - outer[0], lz - outer[1]), camera.SEARCH_LANDS)
        for centre, front in (((2.0, 0.0), 2.0), ((0.0, -3.0), 1.5)):
            shock = dataclasses.replace(frame, uniforms=dict(frame.uniforms, uShock=(*centre, front, 0.0), uShockPush=1.0))
            far = [math.hypot(*q) / rs for q in overlay._pin_shock(shock).points]
            self.assertGreaterEqual(min(far), overlay.SHOCK_INNER)
            self.assertEqual(far[0], min(far))
        tight = dataclasses.replace(frame, uniforms=dict(frame.uniforms, uShock=(0.5, 0.0, 1.0, 0.0), uShockPush=1.0))
        self.assertIsNone(overlay._pin_shock(tight))

    def test_a_changed_view_or_size_brings_a_new_search(self):
        world = World(seed=1)
        o = overlay.Overlay(overlay.page_index("lens"), overlay.Switches(False, False, True, 0, False))
        rig = CameraRig()
        rig.update(world.ship.pos[0], world.ship.vel[0], world.rs, 0.0)
        first = o.marks_for(quiet_frame(world, rig.view()))
        self.assertEqual((o.searches, len(first)), (1, 1))
        o.marks_for(quiet_frame(world, rig.view()))
        self.assertEqual(o.searches, 1)                          # the same frame: no new search
        rig.target.x += 3.0
        moved = o.marks_for(quiet_frame(world, rig.view()))
        self.assertEqual(o.searches, 2)
        self.assertGreater(abs(moved[0][0] - first[0][0]), 5.0)
        small = o.marks_for(quiet_frame(world, rig.view(), 1280, 720))
        self.assertEqual(o.searches, 3)
        self.assertAlmostEqual(small[0][0], moved[0][0] * 1280 / 1920, delta=1.0)
        o.page = overlay.page_index("shapes")
        o.marks_for(quiet_frame(world, rig.view(), 1280, 720))
        self.assertEqual(o.searches, 4)

    def test_a_marker_off_the_frame_or_under_the_panel_is_dropped(self):
        world = World(seed=1)
        frame = quiet_frame(world)
        left, top, right, bottom = overlay.panel_box(1920, 1080)
        self.assertIsNone(overlay.find_mark(overlay.Target("hud", ((0.5 * (left + right), 0.5 * (top + bottom)),)), frame))
        self.assertIsNone(overlay.find_mark(overlay.Target("hud", ((-3.0, 300.0),)), frame))
        self.assertIsNone(overlay.find_mark(overlay.Target("hud", ((1000.0, 1081.0),)), frame))
        self.assertEqual(overlay.find_mark(overlay.Target("hud", ((1000.0, 500.0),)), frame), (1000.0, 500.0))
        view = frame.view
        under = camera.pick(view, *pixel_to_ndc(0.5 * (left + right), 0.5 * (top + bottom), 1920, 1080),
                            16 / 9, world.rs)
        self.assertIsNone(overlay.find_mark(overlay.Target("plane", ((under[1], under[2]),)), frame))
        off = camera.pick(view, *pixel_to_ndc(1980.0, 500.0, 1920, 1080), 16 / 9, world.rs)
        self.assertIsNone(overlay.find_mark(overlay.Target("plane", ((off[1], off[2]),)), frame))
        on = camera.pick(view, *pixel_to_ndc(1500.0, 700.0, 1920, 1080), 16 / 9, world.rs)
        p = overlay.find_mark(overlay.Target("plane", ((on[1], on[2]),)), frame)
        self.assertLess(math.hypot(p[0] - 1500.0, p[1] - 700.0), 0.05)
        rows = overlay.marker_rows([p], 1920, 1080)
        self.assertTrue(len(rows) > overlay.MARK_SIDES)          # the ring and the line from the panel

    def test_the_pages_pins_find_their_things(self):
        world = World(seed=1, tuning=Tuning(invincible=True))
        world.give_weapon(PULSE)
        k = world.spawn_enemy(ORBITER, 20.0, 15.0)
        rig = CameraRig()
        rig.update(world.ship.pos[0], world.ship.vel[0], world.rs, 0.0)
        frame = quiet_frame(world, rig.view(), score=1234)
        found = {}
        for page in overlay.PAGES:
            found[page.key] = overlay.find_marks(page, frame)
        self.assertEqual(len(found["bent_light"]), 2)            # the ring and the shadow
        self.assertEqual(len(found["lens"]), 1)                  # the ship
        self.assertEqual(len(found["text"]), 1)                  # the score
        self.assertEqual(len(found["weapons"]), 1)               # the meter (no lance live)
        self.assertEqual(len(found["orbit"]), 1)
        self.assertEqual(found["sky"], [])
        ship = self.landing(frame.view, *found["lens"][0], 1920, 1080, world.rs)
        self.assertLess(math.hypot(ship[0] - world.ship.pos[0, 0], ship[1] - world.ship.pos[0, 1]), 0.02)
        orbiter = self.landing(frame.view, *found["orbit"][0], 1920, 1080, world.rs)
        self.assertLess(math.hypot(orbiter[0] - world.enemies.pos[k, 0], orbiter[1] - world.enemies.pos[k, 1]), 0.02)


class NothingChanges(unittest.TestCase):
    def test_the_world_is_the_same_after_opening_turning_and_closing(self):
        g = stub_game(start_sector=2)
        g.pilot = autopilot
        for _ in range(900):                                     # 15 s in: waves and the belt
            g.frame(FRAME, draw=False)
        world = g.world
        world.give_weapon(PULSE)
        digest, steps = world.digest(), world.steps
        key(g, glfw.KEY_I)
        g.draw_lists(g.accumulator / app.DT)
        for _ in range(len(overlay.PAGES) + 1):
            for show in range(3):
                key(g, glfw.KEY_SPACE)
                g.frame(FRAME, draw=False)
                g.draw_lists(g.accumulator / app.DT)
            press(g, move=(1.0, 0.0))
        key(g, glfw.KEY_ESCAPE)
        for _ in range(30):
            g.frame(FRAME, draw=False)
        self.assertIs(g.world, world)
        self.assertEqual((world.digest(), world.steps), (digest, steps))
        self.assertEqual(g.state, screens.PAUSED)


if __name__ == "__main__":
    unittest.main()
