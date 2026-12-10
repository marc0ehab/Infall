"""Checks the saved settings (infall/settings.py): what the file holds, that a save reads back
the same, that no file can stop the game from loading, and that a save is whole or not at all.
Each test works in a folder of its own, removed afterwards; none touches the game's own
settings.json. tools/check_settings.py checks the game's side: when it saves and what it sends
the mixer.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_settings -v
"""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens, settings  # noqa: E402
from infall.render import ships  # noqa: E402
from infall.sim import difficulty  # noqa: E402

FULL = screens.VOLUME_STEPS
DEFAULTS = ("pilot", "kestrel", [FULL, FULL])


def said(fn, *args):
    """fn(*args)'s result, and what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args)
    return result, out.getvalue()


def chosen(h: screens.Hangar) -> tuple[str, str, list[int]]:
    return h.chosen_level.key, h.chosen_ship.key, list(h.volumes)


class InAFolder(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.folder = pathlib.Path(self.dir.name)
        self.path = self.folder / "settings.json"

    def tearDown(self):
        self.dir.cleanup()

    def loaded(self) -> tuple[screens.Hangar, str]:
        """A fresh hangar loaded from self.path, and what loading printed."""
        h = screens.Hangar()
        _, out = said(settings.load, self.path, h)
        return h, out


class TheFile(InAFolder):
    def test_it_holds_the_keys_and_the_volumes_in_percent(self):
        h = screens.Hangar(level=3, ship=4, volumes=[7, 4])
        self.assertEqual(settings.of(h), {"version": 1, "mode": "campaign", "difficulty": "event_horizon",
                                          "ship": "corsair", "music": 70, "effects": 40})
        self.assertEqual(settings.of(screens.Hangar()),
                         {"version": 1, "mode": "campaign", "difficulty": "pilot", "ship": "kestrel", "music": 100,
                          "effects": 100})

    def test_every_choice_reads_back_the_same(self):
        hangars = [screens.Hangar(level=lv, ship=s, volumes=[(lv + s) % (FULL + 1), FULL - s])
                   for lv in range(len(difficulty.LEVELS)) for s in range(len(ships.STYLES))]
        hangars += [screens.Hangar(volumes=[n, FULL - n]) for n in range(FULL + 1)]
        for h in hangars:
            ok, out = said(settings.save, settings.of(h), self.path)
            self.assertTrue(ok)
            self.assertEqual(out, "")
            back, out = self.loaded()
            self.assertEqual(chosen(back), chosen(h))
            self.assertEqual(out, "", "a good file loads without a word")

    def test_it_is_plain_json_with_one_kind_of_line_end(self):
        settings.save(settings.of(screens.Hangar(volumes=[3, 9])), self.path)
        raw = self.path.read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertEqual(json.loads(raw.decode("utf-8"))["effects"], 90)

    def test_no_file_gives_the_defaults_without_a_word(self):
        h, out = self.loaded()
        self.assertEqual(chosen(h), DEFAULTS)
        self.assertEqual(out, "")
        self.assertFalse(self.path.exists(), "loading writes nothing")


class ABadFile(InAFolder):
    # (what the file holds, what the hangar gets, whether loading says something)
    CASES = [
        (b"", DEFAULTS, True),
        (b"\xef\xbb\xbf" + b'{"difficulty": "veteran", "ship": "halo", "music": 30, "effects": 60}',
         ("veteran", "halo", [3, 6]), False),                          # a BOM, as Notepad writes
        (b"[1, 2]", DEFAULTS, True),
        (b'"pilot"', DEFAULTS, True),
        (b"\xff\xfe{ not utf-8 }", DEFAULTS, True),
        (b'{"music": 50', DEFAULTS, True),                                  # cut short
        (b"[" * 100_000 + b"]" * 100_000, DEFAULTS, True),                  # nested too deep to read
        (b'{"music": true}', DEFAULTS, True),                              # a bool would pass for a number
        (b'{"music": NaN}', DEFAULTS, True),                               # Python's json reads these three
        (b'{"music": Infinity, "effects": -Infinity}', DEFAULTS, True),
        (b'{"music": 1e999}', DEFAULTS, True),
        (b'{"music": "70"}', DEFAULTS, True),
        (b'{"music": null}', DEFAULTS, True),
        (b'{"music": [70]}', DEFAULTS, True),
        (b'{"ship": "x-wing", "music": 50}', ("pilot", "kestrel", [5, FULL]), True),   # keeps the rest
        (b'{"ship": ["halo"]}', DEFAULTS, True),
        (b'{"difficulty": 3}', DEFAULTS, True),
        (b'{"difficulty": "VETERAN"}', DEFAULTS, True),                    # keys are lower case
        (b'{"music": 150, "effects": -20}', ("pilot", "kestrel", [FULL, 0]), False),   # past the ends: the ends
        (b'{"music": 1' + b"0" * 400 + b"}", DEFAULTS, False),             # too big for a float: still the top
        (b'{"music": 73, "effects": 28.6}', ("pilot", "kestrel", [7, 3]), False),      # the nearest notch
        (b"{}", DEFAULTS, False),                                          # nothing in it yet
        (b'{"version": 9, "best": {"pilot": 5}, "ship": "manta"}', ("pilot", "manta", [FULL, FULL]), False),
    ]

    def test_no_file_stops_the_game(self):
        for raw, want, complains in self.CASES:
            with self.subTest(raw=raw[:60]):
                self.path.write_bytes(raw)
                h, out = self.loaded()
                self.assertEqual(chosen(h), want)
                self.assertEqual(bool(out), complains, out)
                if complains:
                    self.assertTrue(out.startswith("settings: "), out)
                    self.assertLessEqual(out.count("\n"), 2, "a line per problem, not a traceback")
                self.assertEqual(self.path.read_bytes(), raw, "loading leaves the file as it was")

    def test_a_folder_where_the_file_should_be(self):
        self.path.mkdir()
        h, out = self.loaded()
        self.assertEqual(chosen(h), DEFAULTS)
        self.assertIn("couldn't read", out)


class ASave(InAFolder):
    def test_it_replaces_the_old_file_and_leaves_nothing_beside_it(self):
        settings.save(settings.of(screens.Hangar(ship=1)), self.path)
        settings.save(settings.of(screens.Hangar(ship=3)), self.path)
        self.assertEqual(json.loads(self.path.read_text("utf-8"))["ship"], ships.STYLES[3].key)
        self.assertEqual([p.name for p in self.folder.iterdir()], ["settings.json"])

    def test_one_that_cant_be_written_says_so_and_the_game_goes_on(self):
        missing = self.folder / "no such folder" / "settings.json"
        ok, out = said(settings.save, settings.of(screens.Hangar()), missing)
        self.assertFalse(ok)
        self.assertIn("couldn't save", out)
        self.assertFalse(missing.parent.exists())

    def test_one_that_cant_take_the_files_place_leaves_no_spare(self):
        self.path.mkdir()                                  # a folder in the way: the swap fails
        ok, out = said(settings.save, settings.of(screens.Hangar()), self.path)
        self.assertFalse(ok)
        self.assertIn("couldn't save", out)
        self.assertTrue(self.path.is_dir())
        self.assertEqual([p.name for p in self.folder.iterdir()], ["settings.json"], "the spare is gone")


if __name__ == "__main__":
    unittest.main()
