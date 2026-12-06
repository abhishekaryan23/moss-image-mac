"""Tests for the image-to-SVG layer (no model needed; a fake llama-mtmd-cli stands in for it).

    PYTHONPATH=. .venv/bin/python -m unittest tests.test_svg
"""
import asyncio
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import moss_svg
from moss_client import MossError

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10" fill="red"/></svg>'


def _fake_cli(tmp, stdout, code=0):
    p = Path(tmp) / "llama-mtmd-cli"
    p.write_text("#!/bin/sh\n"
                 f"cat <<'EOF'\n{stdout}\nEOF\n"
                 "echo '0.11.482.626 I mtmd batch encoding done in 10626 ms' >&2\n"
                 f"exit {code}\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


class ExtractTests(unittest.TestCase):
    def test_extracts_first_svg_from_chatter(self):
        self.assertEqual(moss_svg.extract_svg(f"SVG: {SVG}\n trailing"), SVG)

    def test_salvage_keeps_finished_layers(self):
        cut = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><g id="sky"><rect width="10" height="5"/></g>'
               '<g id="sea"><path d="M0 5H10"/><path d="M0 6')
        out = moss_svg.salvage_svg(cut)
        self.assertIn('id="sky"', out)
        self.assertIn('id="sea"', out)
        self.assertNotIn("M0 6", out)
        self.assertTrue(out.endswith("</g></svg>"))

    def test_salvage_nothing_finished(self):
        self.assertIsNone(moss_svg.salvage_svg('<svg viewBox="0 0 1 1"><path d="M0'))

    def test_truncated_svg_is_reported(self):
        with self.assertRaisesRegex(MossError, "cut off"):
            moss_svg.extract_svg('<svg viewBox="0 0 1 1"><path d="M0 0')

    def test_no_svg(self):
        with self.assertRaisesRegex(MossError, "no SVG"):
            moss_svg.extract_svg("hello")

    def test_invalid_xml(self):
        with self.assertRaisesRegex(MossError, "XML"):
            moss_svg.extract_svg("<svg><g></svg>")


class LoopTests(unittest.TestCase):
    def test_finds_numeric_loop_start(self):
        text = '<svg><path d="M0 702 0 696 8 693' + " 800 0" * 200
        i = moss_svg.find_loop(text)
        self.assertIsNotNone(i)
        self.assertLess(i, 40)

    def test_real_svgs_never_look_like_loops(self):
        root = Path(__file__).resolve().parent.parent
        files = [root / "docs/images/example_svg_fox.svg"] + sorted((root / "outputs/svg_demo").glob("*[!_]*.svg"))
        for f in files:
            if not f.exists() or "video" in f.name or "partial" in f.name:
                continue
            text = f.read_text()
            for end in range(256, len(text), 256):
                self.assertIsNone(moss_svg.find_loop(text[:end][-4096:]), f"{f.name} at {end}")


class PileupTests(unittest.TestCase):
    PATH = '<path d="M245 893C249 891 253 889 257 891 259 893 257 895 253 895 249 895 245 893 245 893Z"/>\n'

    def test_repeated_long_path_is_a_loop(self):
        good = "".join(f'<path d="M{i * 9} 10L{i * 9 + 50} 300L{i * 9} 600Z"/>\n' for i in range(100))
        text = "<svg>" + good + self.PATH * 120
        cut = moss_svg.find_pileup(text)
        self.assertIsNotNone(cut)
        self.assertGreaterEqual(cut, len("<svg>" + good) - 2000)  # walks back to about where it began

    def test_spread_out_paths_are_fine(self):
        text = "<svg>" + "".join(f'<path d="M{i * 9} {i % 7 * 50}L{i * 9 + 5} {i % 7 * 50 + 9}Z"/>' for i in range(200))
        self.assertIsNone(moss_svg.find_pileup(text))


class CropTests(unittest.TestCase):
    def test_wide_source_is_cropped_to_its_band(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024"><g/></svg>'
        out = moss_svg.crop_to_source(svg, (1024, 576))
        self.assertIn('viewBox="0 224 1024 576"', out)
        self.assertIn('height="576"', out)

    def test_tall_source(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><g/></svg>'
        self.assertIn('viewBox="224 0 576 1024"', moss_svg.crop_to_source(svg, (576, 1024)))

    def test_square_source_unchanged(self):
        svg = '<svg viewBox="0 0 1024 1024"/>'
        self.assertEqual(moss_svg.crop_to_source(svg, (768, 768)), svg)


class PrepareTests(unittest.TestCase):
    def test_transparent_flattened_on_white_and_letterboxed(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "a.png"
            Image.new("RGBA", (200, 100), (0, 0, 0, 0)).save(src)
            out = Path(d) / "v.png"
            self.assertEqual(moss_svg.prepare(src, out), (200, 100))
            im = Image.open(out)
            self.assertEqual(im.size, (2048, 2048))
            self.assertEqual(im.getpixel((1024, 1024)), (255, 255, 255))  # flattened alpha
            self.assertEqual(im.getpixel((1024, 5)), moss_svg.PAD_COLOR)  # letterbox

    def test_unreadable_image(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "x.png"
            bad.write_text("nope")
            with self.assertRaises(MossError):
                moss_svg.prepare(bad, Path(d) / "v.png")


class VectorizeTests(unittest.TestCase):
    def _run(self, stdout, code=0):
        d = tempfile.mkdtemp()
        cli = _fake_cli(d, stdout, code)
        model = Path(d) / "m.gguf"
        model.write_bytes(b"x")
        src = Path(d) / "in.png"
        Image.new("RGB", (64, 64), "blue").save(src)
        with patch.object(moss_svg, "CLI", cli), patch.object(moss_svg, "MODEL", model), patch.object(moss_svg, "MODEL_Q8", Path(d) / "none.gguf"), \
                patch.object(moss_svg, "MMPROJ", model), patch.object(moss_svg, "TMP_DIR", Path(d) / "tmp"), \
                patch.object(moss_svg, "free_image_backend", return_value=True) as free:
            return moss_svg.vectorize(src, Path(d) / "out.svg"), free

    def test_writes_svg_and_reports_speed(self):
        (path, secs, stats), free = self._run(SVG)
        self.assertEqual(Path(path).read_text(), SVG)
        self.assertEqual(stats["image_encode_s"], 10.6)
        self.assertIn("write_s", stats)
        self.assertTrue(stats["image_backend_stopped"])
        free.assert_called_once()

    def test_cut_off_output_is_salvaged(self):
        (path, secs, stats), _ = self._run('<svg xmlns="http://www.w3.org/2000/svg"><g id="a"><rect width="1" height="1"/></g><g id="b"><path d="M0')
        self.assertTrue(stats["partial"])
        self.assertIn('id="a"', Path(path).read_text())
        self.assertTrue(Path(path).with_suffix(".raw.txt").exists())

    def test_stuck_model_is_stopped_and_salvaged(self):
        import time
        d = tempfile.mkdtemp()
        cli = Path(d) / "llama-mtmd-cli"
        cli.write_text("#!/bin/sh\nprintf '<svg xmlns=\"http://www.w3.org/2000/svg\">\\n<g id=\"sky\"><rect width=\"9\" height=\"9\"/></g>\\n<path d=\"M0'\n"
                       "while true; do printf ' 800 0'; done\n")
        cli.chmod(0o755)
        src = Path(d) / "in.png"
        Image.new("RGB", (64, 64), "blue").save(src)
        t0 = time.time()
        with patch.object(moss_svg, "CLI", cli), patch.object(moss_svg, "MODEL", src), \
                patch.object(moss_svg, "MMPROJ", src), patch.object(moss_svg, "TMP_DIR", Path(d) / "tmp"), \
                patch.object(moss_svg, "free_image_backend", return_value=False):
            path, secs, stats = moss_svg.vectorize(src, Path(d) / "o.svg")
        self.assertLess(time.time() - t0, 10)
        self.assertTrue(stats["stopped_loop"] and stats["partial"])
        self.assertIn('id="sky"', Path(path).read_text())

    def test_process_failure_is_reported(self):
        with self.assertRaisesRegex(MossError, "exit 3"):
            self._run("", code=3)

    def test_cancel_kills_the_model_process(self):
        import threading, time
        d = tempfile.mkdtemp()
        cli = Path(d) / "llama-mtmd-cli"
        cli.write_text("#!/bin/sh\nsleep 30\n")
        cli.chmod(0o755)
        src = Path(d) / "in.png"
        Image.new("RGB", (64, 64), "blue").save(src)
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        t0 = time.time()
        with patch.object(moss_svg, "CLI", cli), patch.object(moss_svg, "MODEL", src), \
                patch.object(moss_svg, "MMPROJ", src), patch.object(moss_svg, "TMP_DIR", Path(d) / "tmp"), \
                patch.object(moss_svg, "free_image_backend", return_value=False):
            with self.assertRaisesRegex(MossError, "cancelled"):
                moss_svg.vectorize(src, Path(d) / "o.svg", cancel_event=cancel)
        self.assertLess(time.time() - t0, 5)

    def test_missing_install_is_reported(self):
        with patch.object(moss_svg, "CLI", Path("/nonexistent/llama-mtmd-cli")):
            with self.assertRaisesRegex(MossError, "setup.sh"):
                moss_svg.vectorize("x.png")


class ModelChoiceTests(unittest.TestCase):
    def test_explicit_and_env_choice(self):
        self.assertEqual(moss_svg.model_path("q5"), moss_svg.MODEL)
        self.assertEqual(moss_svg.model_path("q8"), moss_svg.MODEL_Q8)
        with patch.dict(os.environ, {"MOSS_SVG_QUANT": "q5"}):
            self.assertEqual(moss_svg.model_path(), moss_svg.MODEL)
        with self.assertRaises(MossError):
            moss_svg.model_path("q2")

    def test_default_is_q5_even_with_q8_installed(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"MOSS_SVG_QUANT": ""}):
            q8 = Path(d) / "q8.gguf"
            q8.write_bytes(b"x")
            with patch.object(moss_svg, "MODEL_Q8", q8):
                self.assertEqual(moss_svg.model_path(), moss_svg.MODEL)


class SwapTests(unittest.TestCase):
    def test_swap_off_never_touches_backend(self):
        with patch.dict(os.environ, {"MOSS_SVG_SWAP": "0"}), \
                patch.object(moss_svg, "_image_backend_pid") as pid:
            self.assertFalse(moss_svg.free_image_backend())
            pid.assert_not_called()

    def test_no_backend(self):
        with patch.object(moss_svg, "_image_backend_pid", return_value=None):
            self.assertFalse(moss_svg.free_image_backend())


class GateTests(unittest.TestCase):
    def test_svg_waits_for_image_jobs_and_blocks_new_ones(self):
        import moss_mcp
        gate = moss_mcp._BackendGate()
        order = []

        async def main():
            await gate.image()

            async def svg():
                await gate.svg()
                order.append("svg start")
                await asyncio.sleep(0.05)
                order.append("svg end")
                await gate.svg_done()

            async def img():
                await asyncio.sleep(0.01)
                await gate.image()
                order.append("image 2")
                await gate.image_done()

            t1 = asyncio.create_task(svg())
            await asyncio.sleep(0.02)
            order.append("image 1 done")
            await gate.image_done()
            t2 = asyncio.create_task(img())
            await asyncio.gather(t1, t2)

        asyncio.run(main())
        self.assertEqual(order, ["image 1 done", "svg start", "svg end", "image 2"])


if __name__ == "__main__":
    unittest.main()
