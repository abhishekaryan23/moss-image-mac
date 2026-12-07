#!/usr/bin/env python3
"""Animate an SVG made by image_to_svg: named parts get motion, output is an MP4, a looping SVG and a GIF.

Unlimited-SVG names the parts it draws (<g id="tail">, "head", "moon", "background-foliage", ...).
Each part is matched to a motion by its name (tail sway, head tilt, ear twitch, breathing, floating
moon, swaying grass, rising steam, drifting clouds...), around a pivot taken from the part's own
geometry (a tail swings from the end nearest the body, a head tilts at the neck). A slow camera
push-in and back is added. Every motion is periodic over the clip, so the result loops seamlessly.

No model is involved: frames are rendered with resvg in parallel processes and encoded with ffmpeg; a 6 s
1920 px clip takes about 15-25 s and well under 1 GB of memory.

    python3 moss_svg_video.py fox.svg -o fox.mp4 --duration 6
    from moss_svg_video import animate; animate("fox.svg", "fox.mp4")
"""
import argparse
import copy
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from moss_client import MossError

NS = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", NS)
ET.register_namespace("xlink", XLINK)
SMIL_SAMPLES = 48  # keyframes per loop in the animated SVG

# ------------------------------------------------------------------ geometry (2D affine: a b c d e f)

IDENT = (1, 0, 0, 1, 0, 0)


def _mul(m, n):
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D, a * E + c * F + e, b * E + d * F + f)


def _apply(m, x, y):
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_transform(s):
    m = IDENT
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", s or ""):
        v = [float(x) for x in re.findall(_NUM, args)]
        if name == "translate":
            t = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale":
            t = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate":
            r = math.radians(v[0])
            t = (math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0, 0)
            if len(v) == 3:
                t = _mul(_mul((1, 0, 0, 1, v[1], v[2]), t), (1, 0, 0, 1, -v[1], -v[2]))
        elif name == "matrix" and len(v) == 6:
            t = tuple(v)
        elif name == "skewX":
            t = (1, 0, math.tan(math.radians(v[0])), 1, 0, 0)
        elif name == "skewY":
            t = (1, math.tan(math.radians(v[0])), 0, 1, 0, 0)
        else:
            continue
        m = _mul(m, t)
    return m


def path_points(d):
    """Endpoints and control points of a path (enough for a bounding box)."""
    toks = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|" + _NUM, d or "")
    pts, i, cmd = [], 0, None
    x = y = sx = sy = 0.0

    def nums(n):
        nonlocal i
        out = [float(t) for t in toks[i:i + n]]
        i += n
        return out

    while i < len(toks):
        if re.fullmatch(r"[A-Za-z]", toks[i]):
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                x, y = sx, sy
                continue
        if cmd is None:
            break
        rel = cmd.islower()
        C = cmd.upper()
        n = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7}[C]
        if i + n > len(toks) or any(re.fullmatch(r"[A-Za-z]", t) for t in toks[i:i + n]):
            break
        v = nums(n)
        if C == "H":
            x = x + v[0] if rel else v[0]
        elif C == "V":
            y = y + v[0] if rel else v[0]
        elif C == "A":
            x, y = (x + v[5], y + v[6]) if rel else (v[5], v[6])
        else:
            ox, oy = (x, y) if rel else (0, 0)
            for k in range(0, n, 2):
                pts.append((ox + v[k], oy + v[k + 1]))
            x, y = pts[-1]
        pts.append((x, y))
        if C == "M":
            sx, sy = x, y
            cmd = "l" if rel else "L"
    return pts


def _shape_points(el):
    tag = el.tag.split("}")[-1]
    g = lambda k: float(el.get(k, 0) or 0)  # noqa: E731
    if tag == "path":
        return path_points(el.get("d"))
    if tag == "rect":
        x, y, w, h = g("x"), g("y"), g("width"), g("height")
        return [(x, y), (x + w, y + h)]
    if tag in ("circle", "ellipse"):
        rx = g("r") if tag == "circle" else g("rx")
        ry = g("r") if tag == "circle" else g("ry")
        return [(g("cx") - rx, g("cy") - ry), (g("cx") + rx, g("cy") + ry)]
    if tag == "line":
        return [(g("x1"), g("y1")), (g("x2"), g("y2"))]
    if tag in ("polygon", "polyline"):
        v = [float(t) for t in re.findall(_NUM, el.get("points", ""))]
        return list(zip(v[::2], v[1::2]))
    return []


def bbox(el, ids, m=IDENT, depth=0):
    """(x0, y0, x1, y1) of an element in the root's user space, following transforms and <use>."""
    if depth > 20:
        return None
    m = _mul(m, parse_transform(el.get("transform")))
    tag = el.tag.split("}")[-1]
    pts = [_apply(m, *p) for p in _shape_points(el)]
    boxes = [(min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))] if pts else []
    if tag == "use":
        ref = (el.get("href") or el.get(f"{{{XLINK}}}href") or "").lstrip("#")
        if ref in ids:
            um = _mul(m, (1, 0, 0, 1, float(el.get("x", 0) or 0), float(el.get("y", 0) or 0)))
            boxes.append(bbox(ids[ref], ids, um, depth + 1))
    elif tag not in ("defs", "linearGradient", "radialGradient", "clipPath", "mask", "pattern", "symbol"):
        boxes += [bbox(c, ids, m, depth + 1) for c in el]
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


# ------------------------------------------------------------------ motions
# Each motion returns transform components at phase p in [0, 1): ("rotate", deg, cx, cy) | ("translate", dx, dy)
# | ("scale", sx, sy, cx, cy), plus an optional ("opacity", a). Integer frequencies keep the loop seamless.

S = lambda p, k=1, off=0.0: math.sin(2 * math.pi * (k * p + off))  # noqa: E731


def _bump(p, at, width=0.035):
    """A quick 0->1->0 pulse centred on phase `at` (wraps around)."""
    d = min(abs(p - at), 1 - abs(p - at))
    return math.exp(-(d / width) ** 2)


ROLES = [  # (word stems, role); a part's name is split into words and the first role with a matching word wins
    (("blade", "rotor", "propeller", "pinwheel", "fan", "sails"), "spin"),
    # a group that holds a building or landform stays still even if it also holds trees or smoke
    (("house", "farmhouse", "lighthouse", "building", "barn", "farm", "windmill", "tower", "castle", "church",
      "bridge", "cabin", "cottage", "hut", "shed", "home", "city", "town", "village", "cliff", "rock", "mountain",
      "hill", "island", "coast", "shore", "fence", "road", "path"), "static"),
    (("foliage", "grass", "leaf", "leaves", "plant", "tree", "bush", "flower", "reed", "fern", "shrub", "palm",
      "forest", "canopy", "crown", "crop", "wheat", "pine", "oak", "birch", "cypress"), "rustle"),
    (("steam", "smoke", "vapor", "vapour", "fire", "flame", "mist", "aroma", "rising", "puff"), "rise"),
    (("bird", "gull", "seagull", "butterfly", "bee", "bat", "dragonfly", "flock"), "fly"),
    (("boat", "ship", "sailboat", "yacht", "canoe", "raft", "duck", "buoy", "kayak"), "bob"),
    (("background", "backdrop", "bg", "sky", "wall", "floor", "ground", "frame", "border", "outline"), "static"),
    (("text", "title", "word", "letter", "label", "caption", "heading", "type", "logotype", "wordmark"), "static"),
    (("leg", "paw", "feet", "foot", "base", "stand", "table", "saucer", "shadow"), "static"),
    (("tail",), "sway"),
    (("wing",), "flap"),
    (("ear",), "twitch"),
    (("head", "face", "muzzle", "cheek", "snout", "eye", "nose", "mouth", "beak", "whisker", "hair", "hat", "brow"), "head"),
    (("body", "torso", "chest", "belly"), "breathe"),
    (("star", "sparkle", "twinkle", "glint"), "twinkle"),
    (("beam", "glow", "light", "halo", "ray", "rays", "lamp", "window", "windows"), "glow"),
    (("moon", "sun", "planet", "orb", "balloon", "bubble", "lantern"), "float"),
    (("cloud", "fog"), "drift"),
    (("water", "wave", "sea", "ocean", "river", "lake", "surf", "tide"), "wave"),
    (("arm", "hand", "branch"), "sway"),
]


def _words(name):
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower()
    return [w for w in re.split(r"[^a-z]+", name) if w]


def _word_role(w):
    for stems, role in ROLES:
        if any(w in (st, st + "s", st + "es") for st in stems):
            return role
    return None


def role_of(name):
    """The motion for a part name. "lighthouse-beam" is a beam (the last word names the thing); a mixed group
    ("lighthouse-and-trees") stays still when it holds a building or landform."""
    words = _words(name)
    if any(w in ("and", "with", "plus") for w in words):
        roles = [r for r in (_word_role(w) for w in words) if r]
        if any(_word_role(w) == "static" for w in words):
            return "static"
        for stems, role in ROLES:  # otherwise the strongest role in table order
            if role in roles:
                return role
        return "static"
    for w in reversed(words):
        r = _word_role(w)
        if r:
            return r
    return "static"  # unknown parts stay put, so nothing tears away from what it is attached to


def _nearest(box, pt):
    return (min(max(pt[0], box[0]), box[2]), min(max(pt[1], box[1]), box[3]))


def _attach(box, body, centre):
    """Where an appendage joins the figure: the middle of its overlap with the body, else its point nearest the centre."""
    if body:
        x0, y0, x1, y1 = max(box[0], body[0]), max(box[1], body[1]), min(box[2], body[2]), min(box[3], body[3])
        if x1 > x0 and y1 > y0:
            return (x0 + x1) / 2, (y0 + y1) / 2
    return _nearest(box, centre)


def plan_motion(parts, canvas, strength=1.0, canvas_origin=(0, 0)):
    """parts: [(id, role, bbox)]. Returns {id: fn(phase) -> [components]} plus the rig description."""
    W, H = canvas
    body_boxes = [b for _, r, b in parts if r in ("breathe", "head")]
    scenery = ("static", "float", "rustle", "drift", "rise", "wave", "spin", "bob", "fly", "glow", "twinkle")
    fig = [b for _, r, b in parts if r not in scenery] or [b for *_, b in parts]
    cx = (min(b[0] for b in (body_boxes or fig)) + max(b[2] for b in (body_boxes or fig))) / 2
    cy = (min(b[1] for b in (body_boxes or fig)) + max(b[3] for b in (body_boxes or fig))) / 2
    breathers = [b for _, r, b in parts if r == "breathe"]
    body = (min(b[0] for b in breathers), min(b[1] for b in breathers),
            max(b[2] for b in breathers), max(b[3] for b in breathers)) if breathers else None
    head = [b for _, r, b in parts if r == "head"]
    head_box = (min(b[0] for b in head), min(b[1] for b in head), max(b[2] for b in head), max(b[3] for b in head)) if head else None
    k = strength
    breathe_amp = 0.012 * k

    def breathe_lift(p):  # how far the top of the body rises, so the head rides on it
        if not body:
            return 0.0
        return -(body[3] - body[1]) * breathe_amp * (0.5 + 0.5 * S(p, 2))

    def head_tilt(p):
        if not head_box:
            return []
        nx, ny = (head_box[0] + head_box[2]) / 2, head_box[3]
        ang = 3.0 * k * S(p, 1) + 1.5 * k * S(p, 2, 0.25) * _bump(p, 0.55, 0.12)
        return [("translate", 0, breathe_lift(p)), ("rotate", ang, nx, ny)]

    def overscan(b, ax, ay):
        """A part that reaches the canvas edge is enlarged by its motion, so moving it never opens a gap there."""
        x0, y0 = canvas_origin
        sx = 1 + (2 * ax + 2) / max(b[2] - b[0], 1) if (b[0] <= x0 + 2 or b[2] >= x0 + W - 2) else 1
        sy = 1 + (2 * ay + 2) / max(b[3] - b[1], 1) if (b[1] <= y0 + 2 or b[3] >= y0 + H - 2) else 1
        return [("scale", sx, sy, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)] if (sx, sy) != (1, 1) else []

    plans = {}
    for i, (pid, role, b) in enumerate(parts):
        bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        w, h = b[2] - b[0], b[3] - b[1]
        off = (i * 0.137) % 1
        edge = b[0] <= canvas_origin[0] + 2 or b[2] >= canvas_origin[0] + W - 2
        if role == "sway":
            px, py = _attach(b, body, (cx, cy))
            plans[pid] = lambda p, px=px, py=py: [("rotate", 7 * k * S(p, 2), px, py)]
        elif role == "flap":
            px, py = _attach(b, body, (cx, cy))
            plans[pid] = lambda p, px=px, py=py: [("rotate", 14 * k * S(p, 4), px, py)]
        elif role == "twitch":
            plans[pid] = lambda p, bx=bx, b=b: head_tilt(p) + [
                ("rotate", 5 * k * (_bump(p, 0.2) - _bump(p, 0.27) + _bump(p, 0.72)), bx, b[3])]
        elif role == "head":
            plans[pid] = head_tilt
        elif role == "breathe":
            plans[pid] = lambda p: [("scale", 1 + 0.004 * k * (0.5 + 0.5 * S(p, 2)),
                                     1 + breathe_amp * (0.5 + 0.5 * S(p, 2)), (body[0] + body[2]) / 2, body[3])]
        elif role == "float":
            pulse = 0.03 * k if w < 0.25 * W else 0.0  # a wide group (moon and clouds) only floats, never pulses
            plans[pid] = lambda p, bx=bx, by=by, off=off, pulse=pulse: [
                ("translate", 0, 10 * k * S(p, 1, off)), ("scale", 1 + pulse * S(p, 2), 1 + pulse * S(p, 2), bx, by)]
        elif role == "rustle":
            # shear about the group's baseline: every tree/plant keeps its foot and sways by its own height
            plans[pid] = lambda p, b=b, off=off: [("skewx", 2.0 * k * S(p, 2, off) + 0.8 * k * S(p, 5, off), b[3])]
        elif role == "rise":
            plans[pid] = lambda p, bx=bx, b=b, h=h, off=off: [
                ("translate", 3 * k * S(p, 3, off), -0.06 * h * k * S(p, 2, off)),
                ("scale", 1 + 0.04 * k * S(p, 2, off + 0.25), 1 + 0.06 * k * S(p, 2, off), bx, b[3]),
                ("opacity", 0.8 + 0.2 * S(p, 3, off))]
        elif role == "drift":
            plans[pid] = lambda p, b=b, off=off, o=overscan(b, 0.03 * W * k, 0): o + [
                ("translate", 0.03 * W * k * S(p, 1, off), 0)]
        elif role == "wave":
            if edge:  # open water: roll, enlarged so its edges stay outside the frame
                plans[pid] = lambda p, b=b, off=off, o=overscan(b, 6 * k, 3 * k): o + [
                    ("translate", 6 * k * S(p, 2, off), 3 * k * S(p, 4, off))]
            # a river or lake inside the scene stays put: moving it would lift it off its banks
        elif role == "spin":
            plans[pid] = lambda p, bx=bx, by=by: [("rotate", 360 * p, bx, by)]
        elif role == "bob":
            plans[pid] = lambda p, bx=bx, b=b, off=off: [
                ("translate", 0, 4 * k * S(p, 2, off)), ("rotate", 3 * k * S(p, 2, off + 0.2), bx, b[3])]
        elif role == "fly":
            plans[pid] = lambda p, off=off: [("translate", 0.025 * W * k * S(p, 1, off), 8 * k * S(p, 3, off))]
        elif role == "glow":
            plans[pid] = lambda p, off=off: [("opacity", 0.75 + 0.25 * S(p, 3, off))]
        elif role == "twinkle":
            plans[pid] = lambda p, off=off: [("opacity", 0.6 + 0.4 * S(p, 4, off))]
        elif role == "float_small":
            plans[pid] = lambda p, off=off: [("translate", 0, 3 * k * S(p, 1, off))]
    return plans


def camera(p, W, H, zoom=0.06):
    """Slow push-in toward the upper centre and back (viewBox at phase p)."""
    z = 1 - zoom * (0.5 - 0.5 * math.cos(2 * math.pi * p))
    w, h = W * z, H * z
    return ((W - w) / 2, (H - h) * 0.4, w, h)


# ------------------------------------------------------------------ SVG assembly


def _fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _transform_str(comps):
    out = []
    for c in comps:
        if c[0] == "rotate":
            out.append(f"rotate({_fmt(c[1])} {_fmt(c[2])} {_fmt(c[3])})")
        elif c[0] == "translate":
            out.append(f"translate({_fmt(c[1])} {_fmt(c[2])})")
        elif c[0] == "scale":
            _, sx, sy, x, y = c
            out.append(f"translate({_fmt(x)} {_fmt(y)}) scale({sx:.4f} {sy:.4f}) translate({_fmt(-x)} {_fmt(-y)})")
        elif c[0] == "skewx":
            out.append(f"translate(0 {_fmt(c[2])}) skewX({c[1]:.3f}) translate(0 {_fmt(-c[2])})")
    return " ".join(out)


class Scene:
    def __init__(self, svg_text, strength=1.0, camera_zoom=0.06):
        try:
            self.root = ET.fromstring(svg_text)
        except ET.ParseError as e:
            raise MossError(f"not a valid SVG: {e}") from None
        vb = [float(v) for v in re.findall(_NUM, self.root.get("viewBox", ""))]
        if len(vb) == 4:
            self.vb = tuple(vb)
        else:
            self.vb = (0, 0, float(re.sub("[^0-9.]", "", self.root.get("width", "1024")) or 1024),
                       float(re.sub("[^0-9.]", "", self.root.get("height", "1024")) or 1024))
        self.camera_zoom = camera_zoom
        ids = {e.get("id"): e for e in self.root.iter() if e.get("id")}
        self.parts, self.elements = [], {}
        for el in self._candidates():
            b = bbox(el, ids)
            if b and b[2] > b[0] and b[3] > b[1]:
                self.parts.append((el.get("id"), role_of(el.get("id")), b))
                self.elements[el.get("id")] = el
        if not self.parts:
            raise MossError("the SVG has no named parts (<g id=...>) to animate")
        self.plans = plan_motion(self.parts, self.vb[2:], strength, self.vb[:2])
        self.base = {pid: el.get("transform", "") for pid, el in self.elements.items()}
        self.base_op = {pid: float(el.get("opacity", 1) or 1) for pid, el in self.elements.items()}

    def _candidates(self):
        """Top-level named parts; an unnamed or generically named group holding named groups is opened up."""
        skip = {"defs", "style", "title", "desc", "metadata", "linearGradient", "radialGradient"}
        out = []

        def visit(el, depth):
            for c in el:
                tag = c.tag.split("}")[-1]
                if tag in skip:
                    continue
                cid = c.get("id")
                named_kids = tag == "g" and any(k.get("id") and k.tag.split("}")[-1] == "g" for k in c)
                if cid and not (named_kids and role_of(cid) == "static" and depth < 2):
                    out.append(c)
                elif tag == "g" and depth < 2:
                    visit(c, depth + 1)
        visit(self.root, 0)
        return out

    def roles(self):
        """The motion each part actually gets ("static" for one left still, like a river inside the scene)."""
        return {pid: (role if pid in self.plans else "static") for pid, role, _ in self.parts}

    def frame(self, p):
        """Static SVG text of the scene at phase p (for rendering)."""
        for pid, el in self.elements.items():
            comps = self.plans[pid](p) if pid in self.plans else []
            t = " ".join(x for x in (self.base[pid], _transform_str(comps)) if x)
            if t:
                el.set("transform", t)
            elif "transform" in el.attrib:
                del el.attrib["transform"]
            op = [c[1] for c in comps if c[0] == "opacity"]
            if op:
                el.set("opacity", f"{self.base_op[pid] * op[0]:.3f}")
        x, y, w, h = camera(p, *self.vb[2:], self.camera_zoom)
        self.root.set("viewBox", f"{_fmt(self.vb[0] + x)} {_fmt(self.vb[1] + y)} {_fmt(w)} {_fmt(h)}")
        return ET.tostring(self.root, encoding="unicode")

    def animated_svg(self, duration):
        """A self-contained looping SVG (SMIL), playable in any browser, sampled from the same motion."""
        root = copy.deepcopy(self.root)
        root.set("viewBox", " ".join(_fmt(v) for v in self.vb))
        els = {e.get("id"): e for e in root.iter() if e.get("id") in self.elements}
        n = SMIL_SAMPLES
        phases = [i / n for i in range(n + 1)]
        dur = f"{duration:g}s"
        for pid, el in els.items():
            if pid not in self.plans:
                continue
            samples = [self.plans[pid](p) for p in phases]
            # wrap so the SMIL transforms compose after the element's own transform
            wrapper = ET.Element(f"{{{NS}}}g", {"id": f"{pid}-motion"})
            parent = next(pp for pp in root.iter() if el in list(pp))
            idx = list(parent).index(el)
            parent.remove(el)
            wrapper.append(el)
            parent.insert(idx, wrapper)
            for ci, comp in enumerate(samples[0]):
                kind = comp[0]
                series = [s[ci] for s in samples]
                if kind == "opacity":
                    ET.SubElement(wrapper, f"{{{NS}}}animate", {
                        "attributeName": "opacity", "dur": dur, "repeatCount": "indefinite",
                        "values": ";".join(_fmt(c[1]) for c in series)})
                    continue
                if kind == "rotate":
                    specs = [("rotate", ";".join(f"{_fmt(c[1])} {_fmt(c[2])} {_fmt(c[3])}" for c in series))]
                elif kind == "translate":
                    specs = [("translate", ";".join(f"{_fmt(c[1])} {_fmt(c[2])}" for c in series))]
                elif kind == "skewx":
                    y = series[0][2]
                    specs = [("translate", f"0 {_fmt(y)}"), ("skewX", ";".join(f"{c[1]:.3f}" for c in series)),
                             ("translate", f"0 {_fmt(-y)}")]
                else:  # scale about a pivot = translate(p) scale translate(-p)
                    x, y = series[0][3], series[0][4]
                    specs = [("translate", f"{_fmt(x)} {_fmt(y)}"),
                             ("scale", ";".join(f"{c[1]:.4f} {c[2]:.4f}" for c in series)),
                             ("translate", f"{_fmt(-x)} {_fmt(-y)}")]
                for typ, values in specs:
                    ET.SubElement(wrapper, f"{{{NS}}}animateTransform", {
                        "attributeName": "transform", "type": typ, "additive": "sum", "dur": dur,
                        "repeatCount": "indefinite", "values": values})
        cams = [camera(p, *self.vb[2:], self.camera_zoom) for p in phases]
        ET.SubElement(root, f"{{{NS}}}animate", {
            "attributeName": "viewBox", "dur": dur, "repeatCount": "indefinite",
            "values": ";".join(" ".join(_fmt(v) for v in (self.vb[0] + c[0], self.vb[1] + c[1], c[2], c[3])) for c in cams)})
        return ET.tostring(root, encoding="unicode")


# ------------------------------------------------------------------ rendering


def _render_frame(job):
    """Worker: rasterise one frame (resvg holds the GIL, so frames are spread over processes)."""
    import resvg_py
    svg, path, w, h = job
    Path(path).write_bytes(bytes(resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h, background="#ffffff")))


def animate(svg_path, out=None, duration=6.0, fps=24, size=1920, strength=1.0, camera_zoom=0.06,
            gif=True, gif_size=800, gif_fps=20, on_progress=None, cancel_event=None):
    """Turn an SVG with named parts into <out>.mp4, <out>.svg (looping SMIL) and, with gif, <out>.gif (loops forever).

    Returns (mp4, svg, gif or None, seconds, roles).
    """
    try:
        import resvg_py
    except ImportError:
        raise MossError("resvg-py is not installed; run ./setup.sh again (it is in requirements.txt)") from None
    ffmpeg = shutil.which("ffmpeg")
    t0 = time.time()
    duration = max(1.0, min(float(duration), 60.0))
    fps = max(6, min(int(fps), 60))
    size = max(128, min(int(size), 3840)) // 2 * 2  # even sides for H.264
    src = Path(svg_path).expanduser()
    if not src.is_file():
        raise MossError(f"SVG not found: {src}")
    scene = Scene(src.read_text(), strength, camera_zoom)
    out = Path(out).expanduser() if out else src.with_name(src.stem + "_anim.mp4")
    out_svg = out.with_suffix(".svg")
    if out_svg.resolve() == src.resolve():  # never overwrite the source drawing
        out_svg = out.with_name(out.stem + "_animated.svg")
    out.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(scene.animated_svg(duration))
    if not ffmpeg:
        raise MossError(f"animated SVG saved to {out_svg}, but ffmpeg was not found for the MP4 (brew install ffmpeg)")
    n = int(round(duration * fps))
    vw, vh = scene.vb[2], scene.vb[3]
    w, h = (size, int(size * vh / vw) // 2 * 2) if vw >= vh else (int(size * vw / vh) // 2 * 2, size)
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(scene.frame(i / n), str(Path(tmp, f"f{i:05d}.png")), w, h) for i in range(n)]
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
        with ProcessPoolExecutor(workers) as ex:
            futures = [ex.submit(_render_frame, j) for j in jobs]
            for i, f in enumerate(futures):
                if cancel_event is not None and cancel_event.is_set():
                    for x in futures:
                        x.cancel()
                    raise MossError("cancelled")
                f.result()
                if on_progress and i % fps == 0:
                    on_progress(i, n, f"rendering frame {i + 1}/{n}")
        if on_progress:
            on_progress(n, n, "encoding MP4")
        r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.png",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
                            "-tune", "animation",
                            "-movflags", "+faststart", str(out)], capture_output=True, text=True)
        if r.returncode != 0:
            raise MossError(f"ffmpeg failed: {r.stderr.strip()[-400:]}")
        out_gif = None
        if gif:
            if on_progress:
                on_progress(n, n, "encoding GIF")
            out_gif = out.with_suffix(".gif")
            gs = max(64, min(int(gif_size), size))
            # flat vector art: one 256-colour palette for the whole clip and no dithering measured best
            # (44 dB vs 40 dB with 128 colours + Bayer dither, which also washed colours out and added a texture);
            # downscaling the full-size frames with Lanczos also antialiases the edges
            vf = (f"fps={max(5, min(int(gif_fps), fps))},scale={gs}:{gs}:force_original_aspect_ratio=decrease:flags=lanczos,"
                  "split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];"
                  "[b][p]paletteuse=dither=none:diff_mode=rectangle")
            r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.png",
                                "-vf", vf, "-loop", "0", str(out_gif)], capture_output=True, text=True)
            if r.returncode != 0:
                raise MossError(f"ffmpeg GIF encoding failed: {r.stderr.strip()[-400:]}")
            out_gif = str(out_gif)
    return str(out), str(out_svg), out_gif, time.time() - t0, scene.roles()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("svg")
    p.add_argument("-o", "--out", default=None, help="output .mp4 (a looping .svg is written next to it)")
    p.add_argument("--duration", type=float, default=6.0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--size", type=int, default=1920, help="longest side of the MP4 in pixels (default 1920)")
    p.add_argument("--strength", type=float, default=1.0, help="motion amount (0.5 subtle, 1 default, 2 lively)")
    p.add_argument("--zoom", type=float, default=0.06, help="camera push-in (0 = still camera)")
    p.add_argument("--no-gif", action="store_true", help="skip the GIF")
    p.add_argument("--gif-size", type=int, default=800, help="longest side of the GIF (default 800)")
    p.add_argument("--gif-fps", type=int, default=20)
    a = p.parse_args()
    mp4, svg, gif, secs, roles = animate(a.svg, a.out, a.duration, a.fps, a.size, a.strength, a.zoom,
                                         not a.no_gif, a.gif_size, a.gif_fps)
    print(f"Saved {mp4}, {svg}{', ' + gif if gif else ''} in {secs:.1f}s")
    for pid, role in roles.items():
        print(f"  {pid:<28} {role}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MossError as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit(130)
