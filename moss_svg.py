#!/usr/bin/env python3
"""Image -> SVG with Unlimited-SVG (baidu/Unlimited-SVG, MIT) on Apple Silicon.

The model (a 3B MoE with ~0.5B active parameters, Q5_K_M: 2.2 GB + 0.9 GB vision projector) runs in a
patched llama.cpp (patches/llama.cpp-unlimited-svg.patch, built by ./setup.sh --svg) as a one-shot
process: it loads, writes one SVG and exits, so its memory is freed at once.

Weight swap: the MOSS image backend (sd-server, ~9 GB) and the SVG model are never resident together.
Before a vectorize run the local sd-server on MOSS_PORT is stopped; the next image request starts it
again (the MCP server does that automatically). Set MOSS_SVG_SWAP=0 to keep both loaded (needs ~15 GB).

    python3 moss_svg.py photo.png -o photo.svg
    from moss_svg import vectorize; vectorize("logo.png", "logo.svg")
"""
import argparse
import os
import pty
import re
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageOps

import moss_client
from moss_client import MossError

ROOT = Path(__file__).resolve().parent
CLI = ROOT / "bin" / "llama-mtmd-cli"
MODEL = ROOT / "models" / "svg" / "Unlimited-SVG-Q5_K_M.gguf"      # 2.2 GB, installed by setup.sh --svg
MODEL_Q8 = ROOT / "models" / "svg" / "Unlimited-SVG-Q8_0.gguf"     # 3.1 GB, setup.sh --svg-q8
MMPROJ = ROOT / "models" / "svg" / "mmproj-Unlimited-SVG-BF16.gguf"
TMP_DIR = ROOT / "outputs" / ".tmp"

VIEW = 2048                 # the model sees one 2048x2048 view, no tiles (Baidu's infer settings)
PAD_COLOR = (127, 127, 127)  # letterbox colour Baidu pads with
CTX = 32768                 # model context; image takes ~1k tokens
MAX_TOKENS = 30000          # Baidu's cap; complex images can exceed 10k tokens
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.S)


def model_path(quant=None):
    """The GGUF for quant "q5" or "q8"; by default MOSS_SVG_QUANT, else Q5.

    Measured on four MOSS images (docs/performance.md): Q8 is more faithful on simple art (logo +2.9 dB, fox
    +1 dB) but not on scenes, at +0.8 GB and ~10-20% more time, so it is opt-in."""
    quant = (quant or os.environ.get("MOSS_SVG_QUANT", "")).lower()
    if quant in ("q8", "q8_0"):
        return MODEL_Q8
    if quant in ("q5", "q5_k_m"):
        return MODEL
    if quant:
        raise MossError(f"unknown SVG model quant {quant!r} (use q5 or q8)")
    return MODEL


def available():
    """Return None if the vectorizer is installed, else a user-facing reason."""
    missing = [p.name for p in (CLI, MMPROJ) if not p.exists()]
    if not (MODEL.exists() or MODEL_Q8.exists()):
        missing.append(MODEL.name)
    if missing:
        return f"SVG model not installed ({', '.join(missing)} missing). Run {ROOT / 'setup.sh'} --svg."
    return None


def prepare(image_path, out_path):
    """Flatten transparency onto white and letterbox to 2048x2048 on gray, as the model was trained."""
    try:
        img = ImageOps.exif_transpose(Image.open(os.path.expanduser(str(image_path)))).convert("RGBA")
    except (OSError, ValueError) as e:
        raise MossError(f"cannot read image {image_path}: {e}") from None
    flat = Image.new("RGB", img.size, (255, 255, 255))
    flat.paste(img, mask=img.getchannel("A"))
    ImageOps.pad(flat, (VIEW, VIEW), method=Image.Resampling.BICUBIC, color=PAD_COLOR).save(out_path)
    return img.size


def _image_backend_pid():
    """PID of the MOSS sd-server listening on MOSS_PORT, or None (anything else on the port is left alone)."""
    port = moss_client.SERVER.rsplit(":", 1)[-1].strip("/")
    try:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                             capture_output=True, text=True, timeout=5).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    for pid in out:
        comm = subprocess.run(["ps", "-o", "comm=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if comm.endswith("sd-server"):
            return int(pid)
    return None


def free_image_backend(timeout=20):
    """Stop the local MOSS image backend so its ~9 GB is free for the SVG model. Returns True if one was stopped."""
    if os.environ.get("MOSS_SVG_SWAP", "1") == "0":
        return False
    pid = _image_backend_pid()
    if pid is None:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.2)
    os.kill(pid, signal.SIGKILL)
    time.sleep(0.5)
    return True


_TAG = re.compile(r"<(/?)([A-Za-z][\w:.-]*)[^>]*?(/?)>")


def salvage_svg(text, tries=400):
    """Close a cut-off SVG after its last complete element. Returns the SVG or None.

    The model draws back to front, so what survives is the scene minus the layers it never reached.
    """
    start = text.find("<svg")
    if start < 0:
        return None
    body = text[start:]
    cuts = [m.end() for m in re.finditer(r"</\w+>|/>", body)]
    for cut in reversed(cuts[-tries:]):
        stack = []
        for m in _TAG.finditer(body, 0, cut):
            closing, name, selfclosing = m.groups()
            if selfclosing or m.group(0).startswith(("<?", "<!")):
                continue
            if closing:
                if stack and stack[-1] == name:
                    stack.pop()
            else:
                stack.append(name)
        if not stack or stack[0] != "svg":
            continue
        candidate = body[:cut] + "".join(f"</{n}>" for n in reversed(stack))
        try:
            ET.fromstring(candidate)
            return candidate
        except ET.ParseError:
            continue
    return None


LOOP_SPAN = 400  # chars of exactly periodic output that count as a stuck model (never valid SVG)


def find_loop(text, span=LOOP_SPAN, max_period=80):
    """Start index of a degenerate repetition at the end of text ("800 0 800 0 ..."), or None."""
    if len(text) < span:
        return None
    tail = text[-span:]
    for period in range(1, max_period + 1):
        unit = tail[-period:]
        if tail == (unit * (span // period + 2))[-span:]:
            i = len(text) - span
            while i >= period and text[i - period:i] == text[i:i + period]:
                i -= period
            return i
    return None


_PATH_D = re.compile(r'<path\b[^>]*?\sd="([^"]*)"')


def _piled(ds, max_side, max_dupes):
    if len(ds) - len(set(ds)) >= max_dupes:
        return True
    xs, ys = [], []
    for d in ds:
        if re.search(r"[a-df-zA-DF-Z]", re.sub(r"[MLCSQTZHVAmlcsqtzhva]", "", d)):
            return False
        if re.search(r"[a-z]", d.replace("e", "")):  # relative commands: positions unknown without a full parse
            return False
        v = [float(t) for t in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)", d)]
        xs += v[0::2]
        ys += v[1::2]
    return bool(xs) and max(xs) - min(xs) <= max_side and max(ys) - min(ys) <= max_side


def find_pileup(text, window=80, max_side=32.0, max_dupes=40):
    """Start index of a fuzzy loop, or None: the last `window` paths are mostly exact duplicates, or all land in
    one max_side x max_side spot (hundreds of near-identical blobs on one place). Real drawings spread out."""
    ms = list(_PATH_D.finditer(text))
    if len(ms) < window:
        return None
    ds = [m.group(1) for m in ms]
    i = len(ds) - window
    if not _piled(ds[i:], max_side, max_dupes):
        return None
    while i >= 10 and _piled(ds[i - 10:i - 10 + window], max_side, max_dupes):  # walk back to where it began
        i -= 10
    return text.rfind("<", 0, ms[i].start() + 1)


def extract_svg(text):
    """The first complete <svg>...</svg> in the model output, checked to parse as XML."""
    m = SVG_RE.search(text)
    if not m:
        if "<svg" in text:
            raise MossError("the SVG was cut off before </svg> (output limit reached); "
                            "raise max_tokens or simplify the image")
        raise MossError("the model returned no SVG")
    svg = m.group(0)
    try:
        ET.fromstring(svg)
    except ET.ParseError as e:
        raise MossError(f"the model's SVG does not parse as XML: {e}") from None
    return svg


def crop_to_source(svg, src_size):
    """The model draws on a square canvas (it saw a letterboxed 2048x2048 view); crop it back to the source's shape."""
    w, h = src_size
    if abs(w - h) <= max(w, h) * 0.01:
        return svg
    head_m = re.search(r"<svg\b[^>]*>", svg)
    vb_m = re.search(r'viewBox="([^"]+)"', head_m.group(0)) if head_m else None
    vb = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)", vb_m.group(1))] if vb_m else []
    if len(vb) != 4:
        return svg
    x, y, vw, vh = vb
    s = min(vw / w, vh / h)  # source pixels -> viewBox units, as ImageOps.pad scaled it
    cw, ch = w * s, h * s
    cx, cy = x + (vw - cw) / 2, y + (vh - ch) / 2
    f = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")  # noqa: E731
    head = head_m.group(0)
    new = re.sub(r'viewBox="[^"]+"', f'viewBox="{f(cx)} {f(cy)} {f(cw)} {f(ch)}"', head)
    new = re.sub(r'\swidth="[^"]*"', f' width="{f(cw)}"', new)
    new = re.sub(r'\sheight="[^"]*"', f' height="{f(ch)}"', new)
    return svg.replace(head, new, 1)


DEFAULT_TEMPERATURE = 0.3  # finished 7/7 test runs with more detail; greedy (0) got stuck repeating itself in 3/8


def vectorize(image_path, out=None, temperature=DEFAULT_TEMPERATURE, max_tokens=MAX_TOKENS, swap=True,
              on_progress=None, cancel_event=None, allow_partial=True, quant=None, seed=None):
    """Convert a raster image to an SVG file. Returns (svg_path, seconds, stats dict).

    quant: "q5" (2.2 GB, default) or "q8" (3.1 GB, more faithful on logos and simple art); default MOSS_SVG_QUANT or q5.
    seed: makes a sampled run (temperature > 0) repeatable.
    temperature: 0.3 (default) for illustrations and scenes; 0 is Baidu's greedy setting but can get stuck
    repeating itself on busy images; 0.5-0.8 for photos. Each run at temperature > 0 differs: run again for
    another take, or pass seed to repeat one.
    allow_partial: if the output limit cuts the SVG off, keep every layer finished before the cut
    (stats["partial"] is True) instead of failing; the raw output is saved next to `out`.
    swap: stop the MOSS image backend first so the two models never share memory.
    """
    reason = available()
    if reason:
        raise MossError(reason)
    t0 = time.time()
    out = str(out or Path(image_path).with_suffix(".svg"))
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    view = TMP_DIR / f"svg_in_{time.time_ns()}.png"
    src_size = prepare(image_path, view)
    swapped = free_image_backend() if swap else False

    model = model_path(quant)
    if not model.exists():
        raise MossError(f"{model.name} is not installed (run {ROOT / 'setup.sh'} --svg{'-q8' if model == MODEL_Q8 else ''})")
    cmd = [str(CLI), "-m", str(model), "--mmproj", str(MMPROJ), "--image", str(view),
           "-p", " SVG:", "--chat-template", "deepseek-ocr",
           "--temp", str(float(temperature)), "-n", str(int(max_tokens)), "-c", str(CTX),
           "--flash-attn", "off", "-ngl", "99", "--no-warmup"]
    if seed is not None and seed >= 0:
        cmd += ["--seed", str(int(seed))]
    progress = on_progress or (lambda *a: None)
    progress(0, None, "loading SVG model")
    # stdout on a pseudo-terminal: llama-mtmd-cli then flushes every line, so the SVG can be watched as it is
    # written (progress, and stopping a model stuck in a repetition loop at once instead of at max_tokens)
    master, slave = pty.openpty()
    proc = subprocess.Popen(cmd, stdout=slave, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                            start_new_session=True)
    os.close(slave)
    err_lines, t_written, looped = [], {}, {}

    def drain():
        with proc.stderr:
            for line in proc.stderr:
                err_lines.append(line)
                if b"encoding mtmd batch" in line:
                    progress(1, None, "reading image")
                elif b"encoding done" in line:
                    t_written["start"] = time.time()
                    progress(2, None, "writing SVG")

    def watch():
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                os.killpg(proc.pid, signal.SIGKILL)
                return
            time.sleep(0.2)

    threads = [threading.Thread(target=f, daemon=True) for f in (drain, watch)]
    for t in threads:
        t.start()
    chunks, size, checked, pile_checked = [], 0, 0, 0
    try:
        while True:
            try:
                b = os.read(master, 65536)
            except OSError:  # EIO: the child closed the terminal
                break
            if not b:
                break
            chunks.append(b)
            size += len(b)
            if size - checked >= 256:
                checked = size
                tail = b"".join(chunks[-64:]).decode(errors="replace").replace("\r", "")
                stuck = find_loop(tail) is not None
                if not stuck and size - pile_checked >= 4096:
                    pile_checked = size
                    stuck = find_pileup(b"".join(chunks).decode(errors="replace")) is not None
                if stuck:
                    looped["at"] = size
                    os.killpg(proc.pid, signal.SIGKILL)
                    break
                progress(size, None, f"writing SVG ({size // 1024} KB)")
        proc.wait()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        os.close(master)
        view.unlink(missing_ok=True)
    for t in threads:
        t.join(5)
    text = b"".join(chunks).decode(errors="replace").replace("\r\n", "\n")
    if looped:
        cut = find_loop(text)
        if cut is None:
            cut = find_pileup(text)
        text = text[:cut if cut is not None else len(text)]
    if cancel_event is not None and cancel_event.is_set():
        raise MossError("cancelled")
    if proc.returncode != 0 and not looped:
        tail = b"".join(err_lines[-15:]).decode(errors="replace").strip()
        raise MossError(f"SVG model failed (exit {proc.returncode}): {tail[-800:]}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    partial = False
    try:
        svg = extract_svg(text)
    except MossError as e:
        raw = Path(out).with_suffix(".raw.txt")
        raw.write_text(text)
        if looped:
            e = MossError("the model got stuck repeating itself and was stopped")
        svg = salvage_svg(text) if allow_partial and (looped or "cut off" in str(e)) else None
        if svg is None:
            raise MossError(f"{e} (raw model output saved to {raw})") from None
        partial = True
    svg = crop_to_source(svg, src_size)
    Path(out).write_text(svg)
    log = b"".join(err_lines).decode(errors="replace")
    stats = {"source_size": src_size, "svg_bytes": len(svg.encode()), "image_backend_stopped": swapped,
             "partial": partial, "stopped_loop": bool(looped), "model": model.name}
    m = re.search(r"encoding done in (\d+) ms", log)
    if m:
        stats["image_encode_s"] = round(int(m.group(1)) / 1000, 1)
    if "start" in t_written:
        stats["write_s"] = round(time.time() - t_written["start"], 1)
    return out, time.time() - t0, stats


def render_preview(svg_path, size=1024):
    """Rasterise an SVG to PNG with macOS Quick Look (WebKit). Returns the PNG path or None."""
    outdir = TMP_DIR / f"ql_{time.time_ns()}"
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(outdir), str(svg_path)],
                       capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    pngs = list(outdir.glob("*.png"))
    return str(pngs[0]) if pngs else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    p.add_argument("--no-swap", action="store_true", help="keep the MOSS image backend running")
    p.add_argument("--quant", choices=["q5", "q8"], default=None, help="model precision (default q5; q8 is more faithful on logos and simple art)")
    p.add_argument("--seed", type=int, default=None, help="sampling seed (only matters with --temperature > 0)")
    a = p.parse_args()

    def cb(step, total, msg):
        print(f"\r  {msg:<40}", end="", file=sys.stderr, flush=True)
    path, secs, stats = vectorize(a.image, a.out, a.temperature, a.max_tokens, swap=not a.no_swap, on_progress=cb,
                                  quant=a.quant, seed=a.seed)
    print(file=sys.stderr)
    print(f"Saved {path} in {secs:.1f}s {stats}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MossError as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit(130)
