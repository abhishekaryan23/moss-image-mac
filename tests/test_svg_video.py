"""Tests for the SVG animator (no model; renders with resvg, encodes with ffmpeg if present).

    PYTHONPATH=. .venv/bin/python -m unittest tests.test_svg_video
"""
import math
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import moss_svg_video as v
from moss_client import MossError

FOX = """<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">
  <defs><path id="leaf" d="M0 0C5 -10 10 -10 0 -20Z"/></defs>
  <g id="background"><path fill="#fff" d="M0 0H200V200H0Z"/></g>
  <g id="moon"><circle cx="100" cy="20" r="10" fill="#fd0"/></g>
  <g id="grass"><use href="#leaf" transform="translate(30 190) rotate(10)"/></g>
  <g id="tail"><path d="M120 150 l40 0 l0 30 l-40 0z" fill="orange"/></g>
  <g id="body"><rect x="70" y="100" width="60" height="80" fill="orange"/></g>
  <g id="head"><circle cx="100" cy="80" r="20" fill="orange"/></g>
  <g id="ears"><path d="M85 65 L90 45 L95 62 Z M105 62 L110 45 L115 65 Z" fill="black"/></g>
  <g id="layer-1"><rect x="0" y="0" width="5" height="5"/></g>
  <g id="windmill-blades"><path d="M150 40h20v4h-20z"/></g>
  <g id="sea"><rect x="0" y="185" width="200" height="15" fill="navy"/></g>
  <g id="trees"><rect x="10" y="120" width="10" height="60"/><rect x="40" y="100" width="10" height="80"/></g>
</svg>"""


class RoleTests(unittest.TestCase):
    def test_roles_match_whole_words(self):
        cases = {"background-foliage": "rustle", "ears": "twitch", "leftEar": "twitch", "heart": "static",
                 "cheeks-and-muzzle": "head", "front-legs": "static", "rising-steam": "rise",
                 "cup-handle": "static", "moss-wordmark": "static", "tail": "sway", "moon": "float",
                 "windmill-blades": "spin", "windmill": "static", "sailboat": "bob", "seagulls": "fly",
                 "lighthouse-beam": "glow", "lighthouse": "static", "chimney-smoke": "rise", "stars": "twinkle",
                 "river": "wave", "lighthouse-and-trees": "static", "moon-and-clouds": "float",
                 "farmhouse-chimney-smoke": "rise", "middle-trees": "rustle", "tailShade": "sway"}
        for name, role in cases.items():
            self.assertEqual(v.role_of(name), role, name)


class GeometryTests(unittest.TestCase):
    def test_relative_path_and_hv(self):
        pts = v.path_points("M10 10h20v5l-30 0z")
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        self.assertEqual((min(xs), min(ys), max(xs), max(ys)), (0, 10, 30, 15))

    def test_bbox_follows_use_and_transforms(self):
        root = ET.fromstring(FOX)
        ids = {e.get("id"): e for e in root.iter() if e.get("id")}
        b = v.bbox(ids["grass"], ids)
        # leaf spans x 0..10, y -20..0, rotated 10 deg then moved to (30, 190)
        self.assertTrue(26 < b[0] < 31 and 168 < b[1] < 172 and b[3] <= 191, b)

    def test_rotate_about_point(self):
        m = v.parse_transform("rotate(90 100 100)")
        x, y = v._apply(m, 150, 100)
        self.assertAlmostEqual(x, 100, 6)
        self.assertAlmostEqual(y, 150, 6)


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.scene = v.Scene(FOX)

    def test_parts_and_roles(self):
        roles = self.scene.roles()
        self.assertEqual(roles["tail"], "sway")
        self.assertEqual(roles["grass"], "rustle")
        self.assertEqual(roles["layer-1"], "static")

    def test_tail_pivots_where_it_meets_the_body(self):
        rot = self.scene.plans["tail"](0.125)[0]
        self.assertEqual(rot[0], "rotate")
        self.assertAlmostEqual(rot[2], 125)  # middle of the tail/body overlap x 120..130
        self.assertAlmostEqual(rot[3], 165)  # y 150..180

    def test_inland_water_is_reported_still(self):
        scene = v.Scene(FOX.replace('<g id="sea"><rect x="0" y="185" width="200" height="15"', '<g id="river"><rect x="50" y="150" width="100" height="15"'))
        self.assertEqual(scene.roles()["river"], "static")
        self.assertNotIn("river", scene.plans)

    def test_trees_shear_about_their_baseline(self):
        kind, deg, base = self.scene.plans["trees"](0.1)[0]
        self.assertEqual((kind, base), ("skewx", 180))

    def test_edge_water_is_overscanned(self):
        comps = self.scene.plans["sea"](0.3)
        self.assertEqual(comps[0][0], "scale")
        self.assertGreater(comps[0][1], 1.0)

    def test_blades_spin_a_full_turn(self):
        self.assertAlmostEqual(self.scene.plans["windmill-blades"](0.5)[0][1], 180)

    def test_head_and_ears_move_together(self):
        for p in (0.1, 0.4, 0.8):
            head = self.scene.plans["head"](p)
            ears = self.scene.plans["ears"](p)
            self.assertEqual(ears[:len(head)], head)

    def test_loop_is_seamless(self):
        for pid, fn in self.scene.plans.items():
            a, b = fn(0.0), fn(1.0)
            for ca, cb in zip(a, b):
                vals = list(zip(ca[1:], cb[1:]))
                if ca[0] == "rotate":  # a full turn is the same pose
                    vals[0] = (((vals[0][0] - vals[0][1] + 180) % 360) - 180, 0.0)
                for x, y in vals:
                    self.assertTrue(math.isclose(x, y, abs_tol=1e-6), (pid, ca, cb))

    def test_frames_and_animated_svg_parse(self):
        ET.fromstring(self.scene.frame(0.3))
        anim = ET.fromstring(self.scene.animated_svg(4))
        ns = "{http://www.w3.org/2000/svg}"
        self.assertTrue(anim.findall(f".//{ns}animateTransform"))
        self.assertEqual(anim.find(f"{ns}animate").get("attributeName"), "viewBox")

    def test_svg_without_named_parts(self):
        with self.assertRaisesRegex(MossError, "named parts"):
            v.Scene('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="5" height="5"/></svg>')


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class AnimateTests(unittest.TestCase):
    def test_writes_mp4_and_svg(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "fox.svg"
            src.write_text(FOX)
            mp4, svg, gif, secs, roles = v.animate(src, Path(d) / "out.mp4", duration=1, fps=6, size=128, gif_size=96)
            self.assertGreater(Path(mp4).stat().st_size, 1000)
            from PIL import Image
            with Image.open(gif) as im:
                self.assertEqual(im.n_frames, 6)
                self.assertEqual(max(im.size), 96)
                self.assertEqual(im.info.get("loop"), 0)
            ET.parse(svg)
            self.assertEqual(roles["moon"], "float")

    def test_never_overwrites_the_source_svg(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "fox.svg"
            src.write_text(FOX)
            _, svg, *_ = v.animate(src, Path(d) / "fox.mp4", duration=1, fps=6, size=128, gif=False)
            self.assertEqual(src.read_text(), FOX)
            self.assertTrue(svg.endswith("fox_animated.svg"))

    def test_missing_file(self):
        with self.assertRaisesRegex(MossError, "not found"):
            v.animate("/nonexistent.svg")


if __name__ == "__main__":
    unittest.main()
