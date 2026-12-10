"""Checks the two sky shaders as text, since they can't run without a GPU: shaders/sky.glsl (the
smooth sky, baked into a cube map) and shaders/stars.glsl (the stars, drawn per pixel). Both are
pasted into other shaders, so they must keep the two functions those shaders call, keep every
other name behind a "sky" or "star" prefix, declare no uniforms, and agree with each other on
where the galaxy's band is. (tools\\sky_sheet.py checks how they look and what they cost.)

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -p test_sky_shaders.py -v
"""
from __future__ import annotations

import math
import pathlib
import re
import unittest

SHADERS = pathlib.Path(__file__).resolve().parents[1] / "infall" / "render" / "shaders"
PREFIX = {"sky.glsl": "sky", "stars.glsl": "star"}     # every name a file defines starts with this
SHARED = ("BandPole", "CoreDir", "Beacons")            # sky<Name> and star<Name> must both exist and match

NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
FUNCTION = re.compile(r"^(?:[A-Za-z_]\w*\s+)+([A-Za-z_]\w*)\s*\([^()]*\)\s*$", re.S)
VARIABLE = re.compile(r"^(?:[A-Za-z_]\w*\s+)+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*(?:=(.*))?$", re.S)


def code(name: str) -> str:
    """A shader's text without its comments."""
    text = (SHADERS / name).read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def top_level(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """What a shader defines outside any function: ({function: its head}, {variable: its value}).
    A value is the text after the "=", or "" when there is none."""
    functions: dict[str, str] = {}
    variables: dict[str, str] = {}
    depth = 0
    piece = ""
    for ch in text:
        if ch == "{":
            if depth == 0:
                match = FUNCTION.match(piece.strip())
                if match is None:
                    raise AssertionError(f"can't read this as a function's head: {piece.strip()!r}")
                functions[match.group(1)] = " ".join(piece.split())
                piece = ""
            depth += 1
        elif ch == "}":
            depth -= 1
        elif depth == 0:
            if ch == ";":
                statement = piece.strip()
                piece = ""
                if statement:
                    match = VARIABLE.match(statement)
                    if match is None:
                        raise AssertionError(f"can't read this as a declaration: {statement!r}")
                    variables[match.group(1)] = (match.group(2) or "").strip()
            else:
                piece += ch
    if depth != 0:
        raise AssertionError("unbalanced braces")
    return functions, variables


def numbers(value: str) -> list[float]:
    """The numbers written inside a constant's value, in order: vec3(1.0, 2.0, 3.0) gives three.
    The sizes inside type names (the 3 of vec3, the [4] of an array) are not values."""
    value = re.sub(r"\b(?:vec|mat|ivec)\d\b", " ", value)
    value = re.sub(r"\[[^\]]*\]", " ", value)
    return [float(n) for n in NUMBER.findall(value)]


class SkyShadersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = {name: code(name) for name in PREFIX}
        cls.defined = {name: top_level(text) for name, text in cls.text.items()}

    def test_the_two_functions_other_shaders_call(self):
        self.assertEqual(self.defined["sky.glsl"][0].get("skyColour"), "vec3 skyColour(vec3 dir)")
        self.assertEqual(self.defined["stars.glsl"][0].get("starField"),
                         "vec3 starField(vec3 dir, float pixelAngle)")

    def test_every_name_has_its_files_prefix(self):
        for name, prefix in PREFIX.items():
            functions, variables = self.defined[name]
            self.assertGreater(len(functions), 0)
            for defined in list(functions) + list(variables):
                with self.subTest(file=name, name=defined):
                    self.assertTrue(defined.startswith(prefix), f"{defined} must start with {prefix!r}")
                    self.assertGreater(len(defined), len(prefix))

    def test_everything_outside_functions_is_a_constant(self):
        # A plain global would be shared, changeable state between the shaders these are pasted into.
        for name in PREFIX:
            text = self.text[name]
            for variable, value in self.defined[name][1].items():
                with self.subTest(file=name, name=variable):
                    self.assertNotEqual(value, "", f"{variable} has no value")
                    self.assertRegex(text, rf"\bconst\s+\w+\s+{variable}\b")

    def test_no_uniforms_and_no_preprocessor(self):
        # The including shader declares the uniforms; a #define would have no prefix to keep it apart.
        for name, text in self.text.items():
            with self.subTest(file=name):
                self.assertNotRegex(text, r"\buniform\b")
                self.assertNotRegex(text, r"(?m)^\s*#")
                self.assertNotRegex(text, r"\b(?:in|out)\s+vec\d\s+\w+\s*;")

    def test_neither_file_needs_the_other(self):
        # blackhole.frag includes only stars.glsl and sky_bake.frag only sky.glsl.
        self.assertEqual(re.findall(r"\bsky[A-Z]\w*", self.text["stars.glsl"]), [])
        self.assertEqual(re.findall(r"\bstar[A-Z]\w*", self.text["sky.glsl"]), [])
        self.assertEqual(re.findall(r"\buStar\w*", self.text["sky.glsl"]), [])

    def test_only_the_two_star_uniforms_are_used(self):
        for name, text in self.text.items():
            used = set(re.findall(r"\bu[A-Z]\w*", text))
            with self.subTest(file=name):
                self.assertLessEqual(used, {"uStarBrightness", "uStarSize"})

    def test_names_are_defined_before_they_are_used(self):
        # GLSL reads top to bottom: a function or constant can't be used above its definition.
        for name, prefix in PREFIX.items():
            text = self.text[name]
            functions, variables = self.defined[name]
            for defined in list(functions) + list(variables):
                first_use = re.search(rf"\b{defined}\b", text).start()
                head = re.search(rf"\b\w+\s+{defined}\s*[\[(=]", text)
                with self.subTest(file=name, name=defined):
                    self.assertIsNotNone(head)
                    self.assertGreaterEqual(first_use, head.start())

    def test_the_band_is_the_same_in_both_files(self):
        sky, stars = self.defined["sky.glsl"][1], self.defined["stars.glsl"][1]
        for shared in SHARED:
            self.assertIn("sky" + shared, sky)
            self.assertIn("star" + shared, stars)
        # Any other pair with the same name after the prefix is meant to agree too.
        pairs = {n[3:] for n in sky} & {n[4:] for n in stars}
        self.assertGreaterEqual(pairs, set(SHARED))
        for shared in sorted(pairs):
            a, b = numbers(sky["sky" + shared]), numbers(stars["star" + shared])
            with self.subTest(name=shared):
                self.assertGreater(len(a), 0)
                self.assertEqual(a, b)

    def test_the_band_makes_sense(self):
        sky = self.defined["sky.glsl"][1]
        pole, core = numbers(sky["skyBandPole"]), numbers(sky["skyCoreDir"])
        beacons = numbers(sky["skyBeacons"])
        self.assertEqual((len(pole), len(core)), (3, 3))
        self.assertEqual(len(beacons) % 3, 0)
        for vector in [pole, core] + [beacons[i:i + 3] for i in range(0, len(beacons), 3)]:
            with self.subTest(vector=vector):
                self.assertAlmostEqual(math.hypot(*vector), 1.0, places=5)
        # The core lies on the band, a quarter turn from the band's pole.
        self.assertAlmostEqual(sum(p * c for p, c in zip(pole, core)), 0.0, places=5)
        east = numbers(sky["skyBandEast"])
        cross = [core[1] * pole[2] - core[2] * pole[1], core[2] * pole[0] - core[0] * pole[2],
                 core[0] * pole[1] - core[1] * pole[0]]
        for got, want in zip(east, cross):
            self.assertAlmostEqual(got, want, places=5)

    def test_counts_match_their_lists(self):
        # A loop that runs past its list reads rubbish; one that stops short drops entries.
        for name, count, lists, per_entry in (("sky.glsl", "skyNebulaCount", ("skyNebulae", "skyNebulaLight"), (4, 1)),
                                              ("sky.glsl", "skyBeaconCount", ("skyBeacons",), (3,)),
                                              ("sky.glsl", "skyShellCount", ("skyShells",), (4,)),
                                              ("stars.glsl", "starBeaconCount", ("starBeacons",), (3,)),
                                              ("stars.glsl", "starLayerCount", ("starLayers", "starLight"), (4, 2))):
            variables = self.defined[name][1]
            n = int(numbers(variables[count])[0])
            for listed, size in zip(lists, per_entry):
                with self.subTest(name=listed):
                    self.assertEqual(len(numbers(variables[listed])), n * size)
                    self.assertRegex(self.text[name], rf"\b{listed}\s*\[\s*{n}\s*\]")


if __name__ == "__main__":
    unittest.main()
