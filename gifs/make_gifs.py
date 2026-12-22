"""Draw the animated GIF for every part of alexnet-to-llms.html, and embed each one in the page.

GIFs are written into one folder per part of the page, matching experiments/:
gifs/nn_to_attention/ (Part I), gifs/embeddings/ (Part II) and gifs/attention_to_llms/ (Part III).

    uv run --with pillow python gifs/make_gifs.py              # all GIFs
    uv run --with pillow python gifs/make_gifs.py attention    # just one

Rerunning is safe: GIFs are overwritten and a GIF already embedded in the page is left alone.
"""

from __future__ import annotations

import math
import random
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent / "alexnet-to-llms.html"

W, H, S = 840, 360, 2
BG, INK, MUTED = "#ffffff", "#1f2328", "#656d76"
IDLE, IDLE_EDGE, EDGE = "#eef1f4", "#d0d7de", "#57606a"
ACTIVE, DONE, SKIP, BACK = "#f76707", "#8fb4ff", "#2da44e", "#8250df"

FONTS = ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _font_cache:
        path = next((p for p in FONTS if Path(p).exists()), None)
        _font_cache[size] = ImageFont.truetype(path, size * S) if path else ImageFont.load_default(size=size * S)
    return _font_cache[size]


def shade(color: str, f: float) -> str:
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(c * f))) for c in (r, g, b))


class Frame:
    def __init__(self, title: str, part: str, caption: str) -> None:
        self.img = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.img)
        self.text(28, 26, title, 21, INK, "lm")
        self.text(W - 28, 26, part, 14, MUTED, "rm")
        self.d.rounded_rectangle(self._xy(24, 302, W - 24, 346), radius=10 * S, fill="#f6f8fa", outline=IDLE_EDGE)
        size = 16
        while size > 11 and self.d.textlength(caption, font=font(size)) > (W - 80) * S:
            size -= 1
        self.text(W / 2, 324, caption, size, INK)

    @staticmethod
    def _xy(*v: float) -> list[float]:
        return [c * S for c in v]

    def text(self, x, y, s, size=15, fill=INK, anchor="mm") -> None:
        self.d.text((x * S, y * S), s, font=font(size), fill=fill, anchor=anchor)

    def box(self, cx, cy, w, h, label="", fill=IDLE, edge=IDLE_EDGE, size=15, color=INK, sub="") -> None:
        self.d.rounded_rectangle(self._xy(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                                 radius=8 * S, fill=fill, outline=edge, width=S)
        if sub:
            self.text(cx, cy - 8, label, size, color)
            self.text(cx, cy + 11, sub, 11, color if color != INK else MUTED)
        elif label:
            self.text(cx, cy, label, size, color)

    def circle(self, cx, cy, r, label, fill=IDLE, edge=EDGE) -> None:
        self.d.ellipse(self._xy(cx - r, cy - r, cx + r, cy + r), fill=fill, outline=edge, width=S)
        self.text(cx, cy - 1, label, 18)

    def arrow(self, points, color=EDGE, width=1.5, head=True, dashed=False) -> None:
        pts = [(x * S, y * S) for x, y in points]
        segments = list(zip(pts, pts[1:]))
        for (x0, y0), (x1, y1) in segments:
            if dashed:
                length = math.hypot(x1 - x0, y1 - y0)
                steps = max(int(length / (8 * S)), 1)
                for i in range(0, steps, 2):
                    a, b = i / steps, min((i + 1) / steps, 1)
                    self.d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                                 (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=color, width=int(width * S))
            else:
                self.d.line([(x0, y0), (x1, y1)], fill=color, width=int(width * S))
        if head:
            (x0, y0), (x1, y1) = segments[-1]
            ang = math.atan2(y1 - y0, x1 - x0)
            size = (5 + width * 1.5) * S
            left = (x1 - size * math.cos(ang - 0.45), y1 - size * math.sin(ang - 0.45))
            right = (x1 - size * math.cos(ang + 0.45), y1 - size * math.sin(ang + 0.45))
            self.d.polygon([(x1, y1), left, right], fill=color)

    def dot(self, cx, cy, color=EDGE, r=3) -> None:
        self.d.ellipse(self._xy(cx - r, cy - r, cx + r, cy + r), fill=color)

    def bar(self, x, y_base, w, h, color) -> None:
        self.d.rectangle(self._xy(x - w / 2, y_base - h, x + w / 2, y_base), fill=color)

    def vector(self, cx, cy, values, color=DONE, cell=11) -> None:
        x0 = cx - cell * len(values) / 2
        for i, v in enumerate(values):
            self.d.rectangle(self._xy(x0 + i * cell, cy - 9, x0 + (i + 1) * cell - 1, cy + 9),
                             fill=shade(color, 0.55 + 0.6 * v), outline=BG)

    def image(self) -> Image.Image:
        return self.img.resize((W, H), Image.LANCZOS)


def hot(on: bool, base: str = IDLE) -> tuple[str, str, str]:
    return (ACTIVE, shade(ACTIVE, 0.8), "#ffffff") if on else (base, IDLE_EDGE, INK)


ALEXNET_LAYERS = [
    ("input", 224, 3, False, "Input: 224×224 RGB patch, training-set mean subtracted"),
    ("conv1", 55, 96, True, "conv1: 96 kernels 11×11, stride 4 → 55×55×96 · ReLU · LRN"),
    ("pool1", 27, 96, True, "max-pool 3×3, stride 2 (overlapping) → 27×27×96"),
    ("conv2", 27, 256, True, "conv2: 256 kernels 5×5, each GPU sees its own half → 27×27×256 · ReLU · LRN"),
    ("pool2", 13, 256, True, "max-pool 3×3, stride 2 → 13×13×256"),
    ("conv3", 13, 384, True, "conv3: 384 kernels 3×3, connected across both GPUs → 13×13×384 · ReLU"),
    ("conv4", 13, 384, True, "conv4: 384 kernels 3×3, per GPU → 13×13×384 · ReLU"),
    ("conv5", 13, 256, True, "conv5: 256 kernels 3×3, per GPU → 13×13×256 · ReLU"),
    ("pool5", 6, 256, True, "max-pool 3×3, stride 2 → 6×6×256 = 9,216 features"),
    ("fc6", 0, 4096, False, "fc6: 4,096 units · ReLU · dropout 0.5"),
    ("fc7", 0, 4096, False, "fc7: 4,096 units · ReLU · dropout 0.5"),
    ("fc8", 0, 1000, False, "fc8: 1,000-way softmax over ImageNet classes"),
]


def _alexnet_geometry():
    blocks, x = [], 0.0
    for _, side, ch, _, _ in ALEXNET_LAYERS:
        if side:
            h = 30 + 92 * math.sqrt(side / 224)
            t = 5 + 22 * (ch / 384) if ch > 3 else 4
            d = h * 0.42
        else:
            h, t, d = 34 + 18 * math.log2(ch / 500), 9, 7
        blocks.append((x, h, t, d))
        x += t + d + 32
    scale = (W - 100) / (x - 32)
    return [(50 + bx * scale, h, t * scale, d * scale) for bx, h, t, d in blocks]


def _alexnet_block(f: Frame, x, h, t, dep, color, split, cy=165):
    top, bot = cy - h / 2, cy + h / 2
    ox, oy = dep, -dep * 0.75
    p = lambda *pts: [(a * S, b * S) for a, b in pts]
    f.d.polygon(p((x, top), (x + t, top), (x + t + ox, top + oy), (x + ox, top + oy)), fill=shade(color, 1.08), outline=EDGE)
    f.d.polygon(p((x + t, top), (x + t + ox, top + oy), (x + t + ox, bot + oy), (x + t, bot)), fill=shade(color, 0.82), outline=EDGE)
    f.d.rectangle([x * S, top * S, (x + t) * S, bot * S], fill=color, outline=EDGE)
    if split:
        f.d.line(p((x, cy), (x + t, cy), (x + t + ox, cy + oy)), fill=EDGE, width=S)


def alexnet():
    geo = _alexnet_geometry()
    frames = []
    for active in range(len(ALEXNET_LAYERS) + 1):
        final = active == len(ALEXNET_LAYERS)
        caption = ("The softmax over 1,000 classes · 18.2% top-5 error on ILSVRC-2012 val (1 CNN)"
                   if final else ALEXNET_LAYERS[active][4])
        f = Frame("AlexNet (Krizhevsky, Sutskever & Hinton, 2012)", "Part 1", caption)
        for i, ((name, _, _, split, _), (x, h, t, dep)) in enumerate(zip(ALEXNET_LAYERS, geo)):
            color = DONE if i < active or final else ACTIVE if i == active else "#d0d7de"
            _alexnet_block(f, x, h, t, dep, color, split)
            f.text(x + t / 2, 270, name, 12, ACTIVE if i == active else MUTED)
            if i + 1 < len(geo):
                nx = geo[i + 1][0]
                if nx - 4 > x + t + dep + 4:
                    f.arrow([(x + t + dep + 4, 165), (nx - 4, 165)], ACTIVE if i + 1 == active else EDGE, 1)
        frames.append((f.image(), 2600 if final else 1300))
    return frames


def residual():
    steps = [
        ("x", "x enters the block"),
        ("F", "The sub-layer (attention or an MLP) computes F(x)"),
        ("skip", "The skip connection carries x past the sub-layer, unchanged"),
        ("add", "The block outputs x + F(x), so F only has to learn a correction to x"),
        ("norm", "Layer normalization rescales the sum to keep activations in a stable range"),
        ("back", "Backward: the gradient flows straight back along the skip, so 100+ layers still train"),
    ]
    frames = []
    for key, caption in steps:
        f = Frame("Residual block + normalization", "Part 2", caption)
        fill, edge, color = hot(key == "x")
        f.box(80, 190, 64, 44, "x", fill, edge, 18, color)
        fill, edge, color = hot(key == "F")
        f.box(300, 190, 170, 64, "F(x)", fill, edge, 18, color, sub="attention or MLP")
        f.circle(480, 190, 20, "+", ACTIVE if key == "add" else IDLE)
        fill, edge, color = hot(key == "norm")
        f.box(630, 190, 130, 50, "LayerNorm", fill, edge, 16, color)
        f.box(775, 190, 54, 44, "y", DONE if key in ("norm", "back") else IDLE, IDLE_EDGE, 18)

        main = BACK if key == "back" else EDGE
        if key == "back":
            f.arrow([(748, 190), (695, 190)], BACK, 2)
            f.arrow([(565, 190), (500, 190)], BACK, 2)
            f.arrow([(460, 190), (385, 190)], BACK, 1)
            f.arrow([(215, 190), (112, 190)], BACK, 1)
            f.arrow([(480, 170), (480, 95), (80, 95), (80, 168)], BACK, 3)
            f.text(280, 80, "gradient takes the skip: no shrinking through F", 13, BACK)
        else:
            f.arrow([(112, 190), (215, 190)], ACTIVE if key == "F" else main, 1.5)
            f.arrow([(385, 190), (460, 190)], ACTIVE if key == "add" else main, 1.5)
            f.arrow([(500, 190), (565, 190)], ACTIVE if key == "norm" else main, 1.5)
            f.arrow([(695, 190), (748, 190)], main, 1.5)
            skip_on = key in ("skip", "add")
            f.arrow([(80, 168), (80, 95), (480, 95), (480, 170)], SKIP if skip_on else EDGE, 3 if skip_on else 1.5)
            f.text(280, 80, "skip connection: identity, no parameters", 13, SKIP if skip_on else MUTED)
        f.text(480, 240, "x + F(x)", 14, ACTIVE if key == "add" else MUTED)
        frames.append((f.image(), 2400))
    return frames


def tokens():
    pieces = ['"un"', '"believ"', '"ably"', '" good"']
    ids = [403, 22175, 1812, 1695]
    rows = ["0", "1", "…", "403", "…", "1695", "1812", "…", "22175", "…"]
    rng = random.Random(3)
    vectors = [[rng.random() for _ in range(6)] for _ in ids]
    xs = [80, 185, 290, 395]
    steps = ([("text", "Raw text arrives as one string of characters"),
              ("split", "A BPE tokenizer splits it into frequent sub-word pieces"),
              ("ids", "Each piece is replaced by its integer id in the vocabulary (ids illustrative)")]
             + [(f"look{i}", f"Lookup: id {ids[i]} selects row {ids[i]} of the embedding matrix") for i in range(4)]
             + [("done", "One learned vector per token: this is what the network actually reads")])
    frames = []
    for n, (key, caption) in enumerate(steps):
        f = Frame("Text → tokens → embedding vectors", "Part 3", caption)
        f.box(237, 75, 330, 36, "unbelievably good", ACTIVE if key == "text" else IDLE,
              IDLE_EDGE, 17, "#ffffff" if key == "text" else INK)
        looked = n - 3
        for i, x in enumerate(xs):
            if n >= 1:
                f.box(x, 135, 92, 32, pieces[i], ACTIVE if key == "split" else DONE, IDLE_EDGE, 14,
                      "#ffffff" if key == "split" else INK)
            if n >= 2:
                on = key == "ids" or key == f"look{i}"
                f.box(x, 185, 80, 30, str(ids[i]), ACTIVE if on else IDLE, IDLE_EDGE, 14, "#ffffff" if on else INK)
                f.arrow([(x, 152), (x, 168)], EDGE, 1)
            if looked > i or key == "done":
                f.vector(x, 245, vectors[i])
                f.arrow([(x, 201), (x, 233)], EDGE, 1)
        mx, top, rh = 560, 62, 22
        f.text(mx + 115, top - 2, "embedding matrix (vocab × d)", 13, MUTED)
        for r, label in enumerate(rows):
            y = top + 12 + r * rh
            target = key.startswith("look") and label == str(ids[int(key[-1])])
            f.d.rectangle(f._xy(mx, y, mx + 230, y + rh - 3), fill=ACTIVE if target else IDLE, outline=IDLE_EDGE)
            f.text(mx + 8, y + rh / 2 - 1, label, 12, "#ffffff" if target else MUTED, "lm")
            if target:
                i = int(key[-1])
                f.arrow([(xs[i] + 40, 185), (mx - 4, y + rh / 2)], ACTIVE, 1.5)
        frames.append((f.image(), 2000 if key != "done" else 2800))
    return frames


def rnn():
    words = ["the", "cat", "sat", "down"]
    xs = [170, 345, 520, 695]
    frames = []
    for t in range(5):
        backward = t == 4
        caption = ("Backprop through time: the gradient passes back through every step and shrinks"
                   if backward else f"Step {t + 1}: h{t + 1} = tanh(W·h{t} + U·x{t + 1}), the same W and U at every step")
        f = Frame("Recurrent neural network, unrolled", "Part 4", caption)
        f.box(60, 175, 44, 34, "h0", IDLE, IDLE_EDGE, 13)
        for i, x in enumerate(xs):
            on = i == t
            fill = ACTIVE if on else DONE if i < t or backward else IDLE
            f.box(x, 175, 110, 58, "RNN", fill, IDLE_EDGE, 16, "#ffffff" if on else INK, sub="shared W, U")
            f.box(x, 265, 70, 28, words[i], ACTIVE if on else IDLE, IDLE_EDGE, 14, "#ffffff" if on else INK)
            f.arrow([(x, 251), (x, 206)], ACTIVE if on else EDGE, 1.5)
            if i < t or (on and not backward) or backward:
                f.box(x, 85, 46, 28, f"y{i + 1}", DONE, IDLE_EDGE, 13)
                f.arrow([(x, 144), (x, 101)], EDGE, 1)
            prev = 82 if i == 0 else xs[i - 1] + 55
            if backward:
                f.arrow([(x - 55, 175), (prev + 2, 175)], BACK, 0.9 + 0.7 * i)
            else:
                f.arrow([(prev, 175), (x - 57, 175)], ACTIVE if on else EDGE, 2 if on else 1.2)
                if i:
                    f.text((prev + x - 55) / 2, 163, f"h{i}", 12, MUTED)
        frames.append((f.image(), 2200))
    return frames


def lstm():
    steps = [
        ("in", "Two separate inputs: the previous hidden state h(t-1) (weights U) and the current input x(t) (weights W)"),
        ("f", "Forget gate f = σ(W_f x + U_f h + b_f) decides what to erase from the cell state"),
        ("ig", "Input gate i = σ(·) decides what to write; candidate g = tanh(·) is the content"),
        ("c", "Update by addition: c(t) = f · c(t-1) + i · g (element-wise)"),
        ("o", "Output gate: h(t) = o · tanh(c(t))"),
        ("flow", "The additive cell-state path keeps gradients alive across many steps"),
    ]
    gx = {"f": 250, "i": 380, "g": 470, "o": 620}
    gy, hy, xy = 230, 262, 286  # gate row, h(t-1) line, x(t) line
    frames = []
    for key, caption in steps:
        f = Frame("Inside an LSTM cell", "Part 5", caption)
        lit = {"in": [], "f": ["f"], "ig": ["i", "g"], "c": [], "o": ["o"], "flow": []}[key]
        top = 90
        cell_color = SKIP if key in ("c", "flow") else EDGE
        f.arrow([(60, top), (780, top)], cell_color, 4 if key in ("c", "flow") else 2)
        f.text(60, top - 16, "c(t-1)", 13, MUTED, "lm")
        f.text(780, top - 16, "c(t)", 13, MUTED, "rm")
        f.circle(gx["f"], top, 16, "×", ACTIVE if key == "f" else IDLE)
        f.circle(425, top, 16, "+", ACTIVE if key == "c" else IDLE)
        f.circle(425, 150, 16, "×", ACTIVE if key == "ig" else IDLE)
        f.box(gx["o"], 140, 64, 28, "tanh", ACTIVE if key == "o" else IDLE, IDLE_EDGE, 13, "#ffffff" if key == "o" else INK)
        f.circle(gx["o"], 185, 16, "×", ACTIVE if key == "o" else IDLE)
        f.arrow([(gx["o"], top), (gx["o"], 125)], EDGE, 1)
        f.arrow([(gx["o"], 155), (gx["o"], 168)], EDGE, 1)
        f.arrow([(gx["o"] + 16, 185), (775, 185)], ACTIVE if key == "o" else EDGE, 2)
        f.text(780, 202, "h(t)", 13, MUTED, "rm")
        f.arrow([(425, 134), (425, top + 17)], ACTIVE if key in ("ig", "c") else EDGE, 1.5)
        # h(t-1) and x(t) each feed every gate through their own lines (U h and W x)
        hc, xc = (ACTIVE, BACK) if key == "in" else (EDGE, BACK)
        f.arrow([(141, hy), (gx["o"] - 10, hy)], hc, 1.2, head=False)
        f.arrow([(141, xy), (gx["o"] + 10, xy)], xc, 1.2, head=False)
        for name in gx:
            f.dot(gx[name] - 10, hy, hc)
            f.arrow([(gx[name] - 10, hy), (gx[name] - 10, gy + 21)], hc, 1.2)
            f.dot(gx[name] + 10, xy, xc)
            f.arrow([(gx[name] + 10, xy), (gx[name] + 10, gy + 21)], xc, 1.2)
        for name, label, fn in (("f", "f", "σ"), ("i", "i", "σ"), ("g", "g", "tanh"), ("o", "o", "σ")):
            on = name in lit
            f.box(gx[name], gy, 70, 40, label, ACTIVE if on else IDLE, IDLE_EDGE, 16, "#ffffff" if on else INK, sub=fn)
        f.arrow([(gx["f"], gy - 21), (gx["f"], top + 17)], ACTIVE if key == "f" else EDGE, 1.5)
        f.arrow([(gx["i"], gy - 21), (gx["i"], 150), (408, 150)], ACTIVE if key == "ig" else EDGE, 1.5)
        f.arrow([(gx["g"], gy - 21), (gx["g"], 175), (437, 163)], ACTIVE if key == "ig" else EDGE, 1.5)
        f.arrow([(gx["o"], gy - 21), (gx["o"], 202)], ACTIVE if key == "o" else EDGE, 1.5)
        on_in = key == "in"
        f.box(95, hy, 92, 22, "h(t-1)", ACTIVE if on_in else IDLE, IDLE_EDGE, 13, "#ffffff" if on_in else INK)
        f.box(95, xy, 92, 22, "x(t)", BACK if on_in else IDLE, IDLE_EDGE, 13, "#ffffff" if on_in else INK)
        frames.append((f.image(), 2400))
    return frames


def bilstm():
    words = ["the", "bank", "was", "flooded"]
    xs = [180, 360, 540, 720]
    steps = ([(("fwd", i), f"Forward LSTM reads left to right: step {i + 1}, '{words[i]}'") for i in range(4)]
             + [(("bwd", i), f"Backward LSTM reads right to left: '{words[i]}'") for i in (3, 2, 1, 0)]
             + [(("cat", 1), "At 'bank', concatenate both states: it now knows 'flooded' (a river bank)"),
                (("stack", 1), "Stacking: these outputs feed another BiLSTM layer for deeper features")])
    frames = []
    for n, ((mode, k), caption) in enumerate(steps):
        f = Frame("Bidirectional LSTM", "Part 6", caption)
        fwd_done = 4 if n >= 4 else (k + 1 if mode == "fwd" else 0)
        bwd_done = {"fwd": 0, "bwd": 4 - k}.get(mode, 4)
        for i, x in enumerate(xs):
            f.box(x, 272, 90, 28, words[i], ACTIVE if mode in ("fwd", "bwd") and i == k else IDLE, IDLE_EDGE, 14,
                  "#ffffff" if mode in ("fwd", "bwd") and i == k else INK)
            on_f = mode == "fwd" and i == k
            f.box(x, 210, 110, 36, "→ LSTM", ACTIVE if on_f else DONE if i < fwd_done else IDLE, IDLE_EDGE, 14,
                  "#ffffff" if on_f else INK)
            on_b = mode == "bwd" and i == k
            f.box(x, 150, 110, 36, "← LSTM", ACTIVE if on_b else "#c8b5f5" if i >= 4 - bwd_done else IDLE, IDLE_EDGE, 14,
                  "#ffffff" if on_b else INK)
            # the input x(t) (purple) is separate from the hidden state passed along each row (grey)
            f.arrow([(x - 25, 258), (x - 25, 229)], ACTIVE if on_f else BACK, 1.2)
            f.arrow([(x + 25, 258), (x + 25, 242), (x + 64, 242), (x + 64, 182), (x + 30, 182), (x + 30, 169)],
                    ACTIVE if on_b else BACK, 1.2)
            if i < 3:
                f.arrow([(x + 56, 210), (xs[i + 1] - 56, 210)], ACTIVE if mode == "fwd" and i + 1 == k else EDGE, 1.2)
                f.arrow([(xs[i + 1] - 56, 150), (x + 56, 150)], ACTIVE if mode == "bwd" and i == k else EDGE, 1.2)
            if i == 0:
                f.text(x - 31, 244, "x(t)", 12, BACK, "rm")
                f.text((x + xs[1]) / 2 + 4, 199, "h(t-1)", 12, MUTED)
                f.text((x + xs[1]) / 2 + 4, 139, "h(t+1)", 12, MUTED)
            if mode in ("cat", "stack"):
                on = i == 1
                f.vector(x - 18, 85, [0.3, 0.6, 0.9], DONE, 12)
                f.vector(x + 18, 85, [0.8, 0.4, 0.6], "#a78bfa", 12)
                if on:
                    f.d.rounded_rectangle(f._xy(x - 42, 70, x + 42, 100), radius=6 * S, outline=ACTIVE, width=2 * S)
                f.arrow([(x - 18, 192), (x - 18, 97)], EDGE, 1)
                f.arrow([(x + 18, 132), (x + 18, 97)], EDGE, 1)
        if mode == "stack":
            f.box(450, 58, 600, 24, "next BiLSTM layer", ACTIVE, IDLE_EDGE, 13, "#ffffff")
        frames.append((f.image(), 1500 if mode in ("fwd", "bwd") else 2800))
    return frames


def seq2seq():
    src = ["the", "black", "cat"]
    out = ["le", "chat", "noir", "<eos>"]
    dec_in = ["<sos>", "le", "chat", "noir"]
    ex = [90, 200, 310]
    dx = [500, 595, 690, 785]
    steps = ([(("enc", i), f"Encoder reads '{src[i]}' and updates its state") for i in range(3)]
             + [(("ctx", 0), "The final encoder state becomes one fixed-size context vector c")]
             + [(("dec", i), f"Decoder, seeded with c, emits '{out[i]}' and feeds it back as the next input")
                for i in range(4)]
             + [(("neck", 0), "Every word must squeeze through c: the bottleneck attention removes")])
    frames = []
    for (mode, k), caption in steps:
        f = Frame("Sequence to sequence: encoder → context → decoder", "Part 7", caption)
        enc_done = 3 if mode != "enc" else k + 1
        f.d.rounded_rectangle(f._xy(40, 138, 362, 282), radius=10 * S, outline=IDLE_EDGE, width=S)
        f.d.rounded_rectangle(f._xy(470, 138, 832, 282), radius=10 * S, outline=IDLE_EDGE, width=S)
        f.text(655, 62, "softmax over the vocabulary at each step", 12, MUTED)
        for i, x in enumerate(ex):
            on = mode == "enc" and i == k
            f.box(x, 180, 86, 44, "LSTM", ACTIVE if on else DONE if i < enc_done else IDLE, IDLE_EDGE, 14,
                  "#ffffff" if on else INK)
            f.box(x, 262, 74, 26, src[i], IDLE, IDLE_EDGE, 13)
            f.arrow([(x, 248), (x, 204)], ACTIVE if on else EDGE, 1)
            if i < 2:
                f.arrow([(x + 44, 180), (ex[i + 1] - 45, 180)], EDGE, 1)
        ctx_on = mode in ("ctx", "neck")
        f.box(415, 180, 54, 54, "c", ACTIVE if ctx_on else DONE if mode == "dec" else IDLE, IDLE_EDGE, 20,
              "#ffffff" if ctx_on else INK)
        f.arrow([(354, 180), (386, 180)], ACTIVE if mode == "ctx" else EDGE, 1.5)
        f.arrow([(443, 180), (474, 180)], EDGE, 1.5)
        f.text(415, 222, "bottleneck", 12, MUTED)
        dec_done = {"dec": k, "neck": 4}.get(mode, 0)
        for i, x in enumerate(dx):
            on = mode == "dec" and i == k
            f.box(x, 180, 80, 44, "LSTM", ACTIVE if on else DONE if i < dec_done else IDLE, IDLE_EDGE, 14,
                  "#ffffff" if on else INK)
            f.box(x, 262, 70, 26, dec_in[i], IDLE, IDLE_EDGE, 12)
            f.arrow([(x, 248), (x, 204)], EDGE, 1)
            if i < dec_done or on:
                f.box(x, 95, 70, 28, out[i], ACTIVE if on else DONE, IDLE_EDGE, 13, "#ffffff" if on else INK)
                f.arrow([(x, 157), (x, 111)], EDGE, 1)
                if i < 3:
                    f.arrow([(x + 36, 95), (dx[i + 1] - 18, 95), (dx[i + 1] - 18, 248)], EDGE, 1, dashed=True)
            if i < 3:
                f.arrow([(x + 41, 180), (dx[i + 1] - 41, 180)], EDGE, 1)
        f.text(200, 292, "encoder", 12, MUTED)
        f.text(655, 292, "decoder", 12, MUTED)
        frames.append((f.image(), 1500 if mode in ("enc", "dec") else 2800))
    return frames


def attention():
    # One decoder step at a time: query, dot-product scores, softmax weights, weighted sum, and the alignment grid filling in.
    src = ["the", "black", "cat"]
    enc = [[0.9, 0.1, 0.0], [0.0, 0.9, 0.2], [0.1, 0.2, 0.9]]
    steps = [("le", "<bos>", [2.0, 0.2, 0.1]), ("chat", "le", [0.1, 0.3, 2.0]), ("noir", "chat", [0.0, 2.0, 0.3])]
    xs = [95, 225, 355]
    def tint(color, w):
        r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
        return "#%02x%02x%02x" % tuple(int(255 + (c - 255) * w) for c in (r, g, b))
    def fmt(v):
        return "[" + ", ".join(f"{x:.2f}".replace("-", "−") for x in v) + "]"
    rows = []
    for word, prev, q in steps:
        sc = [sum(a * b for a, b in zip(q, h)) for h in enc]
        ex = [math.exp(v) for v in sc]
        w = [v / sum(ex) for v in ex]
        ctx = [sum(w[j] * enc[j][u] for j in range(3)) for u in range(3)]
        rows.append((word, prev, q, sc, w, ctx))
    frames = []
    for t, (word, prev, q, sc, w, ctx) in enumerate(rows):
        top = src[max(range(3), key=lambda j: w[j])]
        captions = [
            f"Decoder step {t + 1}: the top-layer state after '{prev}' is the query s",
            "Dot product of s with each encoder word's top-layer state → one score per word",
            f"Softmax over the 3 source words → attention weights (sum 1), mostly '{top}'",
            f"Weighted sum, unit by unit → context; context + s → dense + softmax → '{word}'",
        ]
        for phase, cap in enumerate(captions):
            f = Frame("Attention, one decoder step at a time", "Part 8", cap)
            f.d.rounded_rectangle(f._xy(28, 58, 420, 228), radius=10 * S, outline=IDLE_EDGE, width=S)
            f.text(34, 48, "attention (scores → softmax → weighted sum)", 12, MUTED, "lm")
            f.d.rounded_rectangle(f._xy(440, 58, 580, 118), radius=10 * S, outline=IDLE_EDGE, width=S)
            f.text(446, 48, "prediction", 12, MUTED, "lm")
            for j, x in enumerate(xs):
                f.box(x, 262, 118, 36, src[j], DONE, IDLE_EDGE, 14, INK, fmt(enc[j]))
                if phase >= 1:
                    f.arrow([(x, 244), (x, 220)], EDGE, 1.2)
                    f.box(x, 205, 78, 28, f"{sc[j]:.2f}".replace("-", "−"), tint(ACTIVE, 0.25), IDLE_EDGE, 13)
                if phase >= 2:
                    f.arrow([(x, 191), (x, 167)], EDGE, 1.2)
                    f.box(x, 152, 78, 28, f"α {w[j]:.2f}", tint(ACTIVE, 0.15 + 0.85 * w[j]), IDLE_EDGE, 13,
                          "#ffffff" if w[j] > 0.5 else INK)
                if phase >= 3:
                    f.arrow([(x, 138), (225 + (x - 225) * 0.45, 104)], ACTIVE, 0.8 + 4 * w[j])
            f.box(510, 262, 128, 36, "query s", ACTIVE if phase <= 1 else IDLE, IDLE_EDGE, 14,
                  "#ffffff" if phase <= 1 else INK, fmt(q))
            if phase == 1:
                for x in xs:
                    f.arrow([(440, 244), (x + 39, 214)], ACTIVE, 1, dashed=True)
            if phase >= 3:
                f.box(225, 88, 300, 32, f"context = {fmt(ctx)}", ACTIVE, IDLE_EDGE, 13, "#ffffff")
                f.arrow([(510, 244), (510, 109)], EDGE, 1.2)
                f.arrow([(375, 88), (446, 88)], ACTIVE, 1.5)
                f.box(510, 88, 124, 38, f"→ '{word}'", DONE, IDLE_EDGE, 14, INK, "dense + softmax")
            # alignment grid: rows = decoder steps done so far
            gx, gy, cw, ch = 652, 118, 54, 36
            f.text(gx + 1.5 * cw, 70, "alignment so far", 12, MUTED)
            for j, s_ in enumerate(src):
                f.text(gx + j * cw + cw / 2, 98, s_, 12, MUTED)
            for r, (wd, _, _, _, wr, _) in enumerate(rows):
                f.text(gx - 10, gy + r * ch + ch / 2, wd, 12, MUTED, "rm")
                filled = r < t or (r == t and phase >= 2)
                for j in range(3):
                    x0, y0 = gx + j * cw, gy + r * ch
                    fill = tint(ACTIVE, 0.1 + 0.9 * wr[j]) if filled else IDLE
                    f.d.rectangle(f._xy(x0, y0, x0 + cw - 2, y0 + ch - 2), fill=fill, outline=IDLE_EDGE)
                    if filled:
                        f.text(x0 + cw / 2 - 1, y0 + ch / 2 - 1, f"{wr[j]:.2f}", 11, "#ffffff" if wr[j] > 0.5 else INK)
            frames.append((f.image(), 2600 if phase == 3 else 1700))
    return frames


def transformer():
    enc = [("emb", "Embedding + positional enc.", 268), ("self", "Multi-head self-attention", 210),
           ("ffn", "Feed-forward", 152)]
    dec = [("demb", "Embedding + positional enc.", 268), ("mask", "Masked self-attention", 220),
           ("cross", "Cross-attention", 172), ("dffn", "Feed-forward", 124), ("out", "Linear + softmax", 72)]
    steps = [
        ("emb", "Tokens become vectors; positional encodings add word order (no recurrence)"),
        ("self", "Self-attention: every token attends to every other token, all in parallel"),
        ("ffn", "A feed-forward MLP is applied to each position separately"),
        ("res", "Every sub-layer is wrapped in a residual + LayerNorm (Part 2); the block repeats ×6"),
        ("mask", "Decoder self-attention is masked: a position cannot look at future tokens"),
        ("cross", "Cross-attention: decoder queries, encoder keys and values (Part 8's attention)"),
        ("out", "A linear layer and softmax turn the last vector into next-token probabilities"),
    ]
    frames = []
    for key, caption in steps:
        f = Frame('The Transformer: "Attention Is All You Need" (2017)', "Part 9", caption)
        for col_x, blocks, label in ((240, enc, "encoder ×6"), (600, dec, "decoder ×6")):
            for name, text, y in blocks:
                on = key == name or (key == "res" and name in ("self", "ffn"))
                f.box(col_x, y, 230, 34, text, ACTIVE if on else IDLE, IDLE_EDGE, 13, "#ffffff" if on else INK)
                if name not in ("emb", "demb", "out"):
                    f.text(col_x + 128, y, "Add & Norm", 10, SKIP if key == "res" else MUTED, "lm")
            ys = [y for _, _, y in blocks]
            for y0, y1 in zip(ys, ys[1:]):
                f.arrow([(col_x, y0 - 17), (col_x, y1 + 17)], EDGE, 1)
            f.text(col_x, 294, label, 12, MUTED)
        f.arrow([(240, 135), (240, 100), (420, 100), (420, 172), (483, 172)], ACTIVE if key == "cross" else EDGE,
                2 if key == "cross" else 1)
        f.text(330, 88, "encoder output (K, V)", 11, MUTED)
        if key == "mask":
            for r in range(4):
                for c in range(4):
                    f.d.rectangle(f._xy(745 + c * 14, 200 + r * 14, 757 + c * 14, 212 + r * 14),
                                  fill=ACTIVE if c <= r else IDLE, outline=IDLE_EDGE)
            f.text(773, 268, "causal mask", 11, MUTED)
        frames.append((f.image(), 2400))
    return frames


def llm():
    prompt, generated = ["The", "cat", "sat"], ["on", "the", "mat"]
    xs = [110 + 105 * i for i in range(6)]
    steps = ([("prefill", "Prefill: the prompt is processed in parallel; its keys (K) and values (V) are cached")]
             + [(f"gen{i}", f"Step {i + 1}: only the newest token computes Q, K, V; Q attends to all cached K → "
                 f"'{generated[i]}'") for i in range(3)]
             + [("done", "Decoder-only + causal mask + next-token prediction: the recipe behind GPT-style LLMs")])
    frames = []
    for n, (key, caption) in enumerate(steps):
        f = Frame("Decoder-only generation with a KV cache", "Part 14", caption)
        gen_count = {"prefill": 0, "done": 3}.get(key, int(key[-1]) + 1 if key.startswith("gen") else 0)
        newest = 2 + gen_count if key.startswith("gen") else None
        tokens = prompt + generated[:gen_count]
        f.text(40, 205, "K", 14, MUTED)
        f.text(40, 245, "V", 14, MUTED)
        for i, tok in enumerate(tokens):
            x = xs[i]
            is_new = i == newest
            is_prompt = i < 3
            f.box(x, 85, 84, 32, tok, ACTIVE if is_new else DONE if is_prompt else "#ffd8a8", IDLE_EDGE, 15,
                  "#ffffff" if is_new else INK)
            for row_y in (205, 245):
                f.box(x, row_y, 56, 28, "", ACTIVE if is_new else "#c9d7f2", IDLE_EDGE)
            if is_new:
                f.box(x, 150, 56, 28, "Q", ACTIVE, IDLE_EDGE, 14, "#ffffff")
                for j in range(i + 1):
                    f.arrow([(x - 8, 164), (xs[j] + (6 if j < i else -2), 190)], ACTIVE, 1.2)
        if key == "prefill":
            for i in range(3):
                f.arrow([(xs[i], 102), (xs[i], 190)], ACTIVE, 1.5)
            f.text(330, 150, "all prompt tokens in one parallel pass", 13, ACTIVE)
        f.text(xs[5] + 70, 225, "cache", 12, MUTED)
        frames.append((f.image(), 2600))
    return frames


def pretrain():
    toks = ["The", "cat", "sat", "on", "the", "mat"]
    xs = [150 + 108 * i for i in range(6)]
    steps = [
        ("gpt", "GPT: every position predicts the next token, seeing only the past"),
        ("bert", "BERT: hide 15% of tokens and predict them from both sides"),
        ("t5", "T5: replace spans with sentinels; the decoder writes the missing spans"),
        ("all", "Same block, different mask and loss. The GPT line became the LLM"),
    ]
    frames = []
    for key, caption in steps:
        f = Frame("Pre-training objectives", "Part 10", caption)
        name = {"gpt": "GPT", "bert": "BERT", "t5": "T5", "all": "GPT"}[key]
        f.text(40, 115, name, 18, ACTIVE, "lm")
        f.text(40, 200, "target", 13, MUTED, "lm")
        f.text(40, 115 + 22, "input", 12, MUTED, "lm")
        if key in ("gpt", "all"):
            inp, out = toks[:5], [None] + toks[1:]
        elif key == "bert":
            inp, out = ["The", "[MASK]", "sat", "on", "the", "[MASK]"], [None, "cat", None, None, None, "mat"]
        else:
            inp, out = ["The", "<X>", "on", "the", "mat"], ["<X>", "cat", "sat", "<Y>"]
        for i, t in enumerate(inp):
            masked = t.startswith("[") or t.startswith("<")
            f.box(xs[i], 115, 96, 40, t, ACTIVE if masked else DONE, IDLE_EDGE, 15, "#ffffff" if masked else INK)
        for i, t in enumerate(out):
            if t is None:
                continue
            x = xs[i - 1] + 54 if key in ("gpt", "all") else xs[i]
            f.box(x, 200, 96, 36, t, "#ffd8a8", IDLE_EDGE, 14)
            if key in ("gpt", "all"):
                f.arrow([(xs[i - 1], 137), (x - 20, 180)], EDGE, 1)
            elif key == "bert":
                f.arrow([(xs[i], 137), (xs[i], 180)], ACTIVE, 1.5)
        if key == "t5":
            f.text(xs[4] + 60, 200, "← decoder output", 13, MUTED, "lm")
        frames.append((f.image(), 2600))
    return frames


def scale():
    lines = ["Translate English to French:", "sea otter => loutre de mer", "peppermint => menthe poivrée", "cheese =>"]
    steps = [(0, "Zero-shot: only a task description and the query"),
             (1, "One-shot: one solved example in the prompt; the weights do not change"),
             (2, "Few-shot: a few examples. The pattern is learned in context, not in the weights"),
             (3, "Attention from \"cheese =>\" looks back at the examples and copies their pattern")]
    frames = []
    for k, caption in steps:
        f = Frame("In-context learning (GPT-3, 2020)", "Part 11", caption)
        shown = [lines[0]] + lines[1:1 + min(k, 2)] + [lines[3]]
        for i, line in enumerate(shown):
            y = 85 + 42 * i
            f.box(300, y, 420, 34, line, ACTIVE if line == lines[3] else DONE, IDLE_EDGE, 15,
                  "#ffffff" if line == lines[3] else INK)
        out_y = 85 + 42 * (len(shown) - 1)
        if k >= 1:
            f.arrow([(512, out_y), (588, out_y)], ACTIVE, 2)
            f.box(650, out_y, 110, 34, "fromage", "#ffd8a8", IDLE_EDGE, 15)
        if k == 3:
            for i in (1, 2):
                f.arrow([(90, out_y - 4), (60, out_y - 30), (60, 85 + 42 * i), (88, 85 + 42 * i)], BACK, 1.5)
            f.text(30, 170, "attention", 12, BACK, "lm")
        frames.append((f.image(), 2600))
    return frames


def laws():
    frames = []
    curves = [(70, 0), (160, 1), (260, 2), (380, 3), (500, 4)]
    for k in range(len(curves) + 2):
        caption = (["Each curve: one model size, trained longer and longer"] * len(curves) +
                   ["The best loss at each budget lies on a straight line: a power law, L ~ C^-0.050",
                    "Chinchilla: at fixed compute, grow parameters and data together (~20 tokens per parameter)"])[k]
        f = Frame("Scaling laws (Kaplan 2020, Chinchilla 2022)", "Part 12", caption)
        f.arrow([(60, 60), (60, 270), (790, 270)], EDGE, 1, head=False)
        f.text(425, 286, "compute (log scale)", 12, MUTED)
        f.text(30, 165, "loss", 12, MUTED)
        for i, (x0, d) in enumerate(curves[:min(k + 1, len(curves))]):
            pts = [(x0 + t * 4, 80 + d * 14 + 150 * (1 - math.exp(-t / 18)) - 0.15 * t) for t in range(0, 60)]
            f.arrow(pts, "#8fb4ff" if k < len(curves) else IDLE_EDGE, 2, head=False)
        if k >= len(curves):
            f.arrow([(80, 110), (770, 255)], ACTIVE, 2.5, head=False, dashed=True)
            f.text(560, 232, "L ~ C^-0.050", 15, ACTIVE, "lm")
        if k == len(curves) + 1:
            f.box(620, 95, 260, 34, "Gopher 280B · 300B tokens", IDLE, IDLE_EDGE, 13)
            f.box(620, 140, 260, 34, "Chinchilla 70B · 1.4T tokens", ACTIVE, IDLE_EDGE, 13, "#ffffff")
        frames.append((f.image(), 1300 if k < len(curves) else 3000))
    return frames


def block():
    variants = [("Multi-head attention (2017)", 8, "Every query head has its own K/V head: 8 K/V heads in the cache"),
                ("Grouped-query attention (2023)", 2, "Groups of 4 query heads share a K/V head: a 4× smaller KV cache"),
                ("Multi-query attention (2019)", 1, "All query heads share one K/V head: 8× smaller cache, some quality lost")]
    frames = []
    for name, kv, caption in variants:
        f = Frame(name, "Part 13", caption)
        qx = [140 + 80 * i for i in range(8)]
        for x in qx:
            f.box(x, 90, 50, 44, "Q", ACTIVE, IDLE_EDGE, 15, "#ffffff")
        width = 640 / kv
        for j in range(kv):
            kx = 100 + j * width + width / 2
            f.box(kx, 210, 70, 44, "K,V", DONE, IDLE_EDGE, 15)
            for i, x in enumerate(qx):
                if int(i * kv / 8) == j:
                    f.arrow([(x, 113), (kx, 186)], EDGE, 1, head=False)
        f.text(40, 90, "query heads", 12, MUTED, "lm")
        f.text(40, 210, "cached", 12, MUTED, "lm")
        f.bar(760, 270, 30, 18 * kv, ACTIVE)
        f.text(760, 285, "cache", 11, MUTED)
        frames.append((f.image(), 2600))
    return frames


def post():
    stages = [("SFT", "demonstrations"), ("Reward model", "rank 4–9 answers"), ("PPO", "reward − β·KL")]
    steps = [(0, "1. Supervised fine-tuning on written demonstrations: learn the assistant format"),
             (1, "2. People rank answers; a reward model learns: P(A beats B) = σ(r_A − r_B)"),
             (2, "3. PPO raises the reward, with a KL penalty to stay near the SFT model"),
             (3, "DPO: one loss on preference pairs replaces steps 2 and 3, with no RL loop")]
    frames = []
    for k, caption in steps:
        f = Frame("From predictor to assistant: RLHF and DPO", "Part 15", caption)
        for i, (name, sub) in enumerate(stages):
            x = 160 + 260 * i
            on = i == k if k < 3 else i == 0
            dim = k == 3 and i > 0
            f.box(x, 120, 210, 64, name, ACTIVE if on else (IDLE if dim else DONE), IDLE_EDGE, 16,
                  "#ffffff" if on else (MUTED if dim else INK), sub=sub)
            if i < 2:
                f.arrow([(x + 107, 120), (x + 151, 120)], EDGE, 1.5)
        if k == 1:
            for i, (ans, score) in enumerate([("answer A", "1st"), ("answer B", "2nd"), ("answer C", "3rd")]):
                f.box(330 + 90 * i, 230, 80, 40, ans, "#ffd8a8", IDLE_EDGE, 12, sub=score)
        if k == 3:
            f.box(550, 230, 470, 48, "DPO: −log σ(β[log π/π_ref (preferred) − log π/π_ref (rejected)])",
                  ACTIVE, IDLE_EDGE, 13, "#ffffff")
            f.arrow([(160, 152), (160, 230), (313, 230)], ACTIVE, 1.5)
        frames.append((f.image(), 2800))
    return frames


def reason():
    question = "5 balls + 2 cans × 3 balls. How many?"
    steps_text = ["Roger started with 5 balls.", "2 cans × 3 balls = 6 balls.", "5 + 6 = 11. The answer is 11."]
    frames = []
    f = Frame("Reasoning: chain of thought", "Part 16", "Standard prompting: one pass straight to the answer, and it is wrong")
    f.box(420, 90, 560, 40, question, DONE, IDLE_EDGE, 15)
    f.box(420, 190, 300, 44, "The answer is 27. (wrong)", IDLE, IDLE_EDGE, 16)
    frames.append((f.image(), 2400))
    for k in range(1, 4):
        f = Frame("Reasoning: chain of thought", "Part 16",
                  "Chain of thought: each written step is context for the next token" if k < 3 else
                  "Writing the steps first: 11, correct. PaLM 540B on GSM8K: 17.9% → 56.9%")
        f.box(420, 90, 560, 40, question, DONE, IDLE_EDGE, 15)
        for i in range(k):
            f.box(420, 150 + 44 * i, 400, 36, steps_text[i], ACTIVE if i == k - 1 else "#ffd8a8", IDLE_EDGE, 14,
                  "#ffffff" if i == k - 1 else INK)
        frames.append((f.image(), 2000 if k < 3 else 2600))
    f = Frame("DeepSeek-R1: learning to reason with RL (GRPO)", "Part 16",
              "Sample a group of answers, reward the correct ones, push towards those better than the group mean")
    for i, ok in enumerate([True, False, True, False]):
        y = 80 + 50 * i
        f.box(250, y, 180, 38, f"answer {i + 1}", DONE, IDLE_EDGE, 14)
        f.box(420, y, 70, 38, "1" if ok else "0", ACTIVE if ok else IDLE, IDLE_EDGE, 15, "#ffffff" if ok else INK)
        f.text(500, y, "+0.87" if ok else "−0.87", 14, ACTIVE if ok else MUTED, "lm")
        f.arrow([(110, 155), (158, y)], EDGE, 1)
    f.box(80, 155, 110, 44, "question", IDLE, IDLE_EDGE, 14)
    f.text(640, 155, "advantage = (r − mean) / std", 14, MUTED)
    frames.append((f.image(), 3000))
    return frames


def gru():
    steps = [
        ("in", "Two separate inputs: the previous state h(t-1) (weights U) and the current input x(t) (weights W). No memory cell"),
        ("r", "Reset gate r = σ(W_r x + U_r h): how much of the past to use for the new content"),
        ("c", "Candidate h~ = tanh(W x + U (r · h(t-1))): new content, built from the reset past"),
        ("z", "Update gate z = σ(W_z x + U_z h): how much to replace"),
        ("out", "h(t) = (1 − z) · h(t-1) + z · h~: keep part of the old state, blend in the new"),
        ("cmp", "Two gates instead of the LSTM's three, and no cell state: fewer parameters, similar results"),
    ]
    frames = []
    for key, caption in steps:
        f = Frame("Inside a GRU (Cho et al. 2014)", "Experiment: gru", caption)
        top, on = 95, lambda *keys: key in keys
        col = lambda *keys: ACTIVE if on(*keys) else EDGE
        f.arrow([(50, top), (800, top)], SKIP if on("out", "cmp") else EDGE, 4 if on("out", "cmp") else 2)
        f.text(50, top - 18, "h(t-1)", 13, MUTED, "lm")
        f.text(800, top - 18, "h(t)", 13, MUTED, "rm")
        # h(t-1) and x(t) are separate inputs. h(t-1) drops from the state line into z and r (U_z h, U_r h);
        # the candidate sees it only through r · h(t-1). x(t) feeds z from the left and r and h~ from above (W x).
        hc = ACTIVE if on("in") else EDGE
        f.dot(70, top, hc)
        f.arrow([(70, top), (70, 215), (465, 215), (465, 229)], hc, 1.2)
        f.dot(285, 215, hc)
        f.arrow([(285, 215), (285, 229)], hc, 1.2)
        f.box(150, 250, 84, 26, "x(t)", BACK if on("in") else IDLE, IDLE_EDGE, 13, "#ffffff" if on("in") else INK)
        f.arrow([(192, 250), (262, 250)], BACK, 1.2)
        f.arrow([(150, 237), (150, 200), (600, 200), (600, 229)], BACK, 1.2)
        f.dot(495, 200, BACK)
        f.arrow([(495, 200), (495, 229)], BACK, 1.2)
        f.box(300, 250, 74, 40, "z", ACTIVE if on("z") else IDLE, IDLE_EDGE, 16, "#ffffff" if on("z") else INK, sub="σ")
        f.box(300, 168, 60, 28, "1 − z", ACTIVE if on("z", "out") else IDLE, IDLE_EDGE, 12, "#ffffff" if on("z", "out") else INK)
        f.arrow([(300, 229), (300, 184)], col("z"), 1.5)
        f.circle(300, top, 16, "×", ACTIVE if on("out") else IDLE)
        f.arrow([(300, 153), (300, 112)], col("z", "out"), 1.5)
        f.arrow([(300, 271), (300, 286), (775, 286), (775, 187)], col("z"), 1.5)
        f.box(480, 250, 74, 40, "r", ACTIVE if on("r") else IDLE, IDLE_EDGE, 16, "#ffffff" if on("r") else INK, sub="σ")
        f.circle(480, 170, 16, "×", ACTIVE if on("r", "c") else IDLE)
        f.arrow([(480, 112), (480, 153)], EDGE, 1)
        f.arrow([(480, 229), (480, 187)], col("r"), 1.5)
        f.box(620, 250, 74, 40, "h~", ACTIVE if on("c") else IDLE, IDLE_EDGE, 16, "#ffffff" if on("c") else INK, sub="tanh")
        f.arrow([(496, 170), (620, 170), (620, 229)], col("c"), 1.5)
        f.circle(760, 170, 16, "×", ACTIVE if on("out") else IDLE)
        f.arrow([(657, 250), (745, 250), (752, 186)], col("c", "out"), 1.5)
        f.circle(760, top, 16, "+", ACTIVE if on("out") else IDLE)
        f.arrow([(760, 153), (760, 112)], col("out"), 1.5)
        if on("cmp"):
            f.text(420, 140, "two gates, no separate cell state (the LSTM has three gates and a cell)", 13, INK)
        frames.append((f.image(), 2600))
    return frames


GIFS = {
    "alexnet": (alexnet, "p-alexnet", "AlexNet's layers lighting up one by one, with each layer's shape"),
    "residual": (residual, "p-deep", "A residual block: x goes through F and around it on a skip path, then LayerNorm"),
    "tokens": (tokens, "p-text", "Text split into BPE tokens, mapped to ids, and looked up in an embedding matrix"),
    "rnn": (rnn, "p-rnn", "An RNN unrolled over four words, passing its hidden state forward"),
    "lstm": (lstm, "p-lstm", "An LSTM cell's forget, input and output gates acting in turn on the cell state"),
    "bilstm": (bilstm, "p-bi", "Forward and backward LSTMs reading a sentence, then concatenated"),
    "seq2seq": (seq2seq, "p-seq2seq", "An encoder squeezing a sentence into one context vector, and a decoder unrolling it"),
    "attention": (attention, "p-attention", "Three decoder steps: the query is scored against each encoder word, softmaxed into weights, mixed into a context that predicts the next word, while the alignment grid fills in row by row"),
    "transformer": (transformer, "p-bridge", "The Transformer's encoder and decoder sub-layers lighting up in order"),
    "gru": (gru, None, "A GRU cell: reset gate, candidate, update gate, then the blended new state"),
    "pretrain": (pretrain, "p-llm", "The same sentence under GPT, BERT and T5 pre-training objectives"),
    "scale": (scale, "p-scale", "A few-shot prompt growing from zero to several examples, then answered"),
    "laws": (laws, "p-laws", "Loss curves for growing model sizes and their power-law frontier"),
    "block": (block, "p-block", "Query heads sharing fewer key/value heads: multi-head, grouped-query, multi-query"),
    "llm": (llm, "p-generate", "Token-by-token generation with a growing key/value cache"),
    "post": (post, "p-post", "RLHF stages lighting up in turn, then DPO replacing the last two"),
    "reason": (reason, "p-reason", "A wrong one-step answer, then chain-of-thought steps, then GRPO scoring a group of answers"),
}


LLM_GIFS = {"pretrain", "scale", "laws", "block", "llm", "post", "reason"}


def folder(name: str) -> str:
    return "attention_to_llms" if name in LLM_GIFS else "nn_to_attention"


def save(name: str, frames: list[tuple[Image.Image, int]]) -> Path:
    sheet = Image.new("RGB", (W, H * len(frames)))
    for i, (img, _) in enumerate(frames):
        sheet.paste(img, (0, H * i))
    palette = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    images = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img, _ in frames]
    out = HERE / folder(name) / f"{name}.gif"
    out.parent.mkdir(exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=[d for _, d in frames], loop=0, optimize=True)
    return out


def embed(name: str, section: str, alt: str, html: str) -> str:
    if f'src="gifs/{folder(name)}/{name}.gif"' in html:
        return html
    head = re.search(rf'<section[^>]*id="{section}"[^>]*>.*?</header>', html, re.S)
    if not head:
        raise SystemExit(f"Section {section!r} not found in {PAGE.name}")
    figure = (f'\n<figure class="gif"><img src="gifs/{folder(name)}/{name}.gif" alt="{alt}" width="{W}" height="{H}" loading="lazy" '
              f'style="display:block;width:100%;max-width:680px;height:auto;margin:0 auto;border-radius:10px;'
              f'border:1px solid var(--border)"></figure>')
    return html[:head.end()] + figure + html[head.end():]


def main() -> None:
    names = sys.argv[1:] or list(GIFS)
    html = PAGE.read_text()
    for name in names:
        draw, section, alt = GIFS[name]
        out = save(name, draw())
        if section:
            html = embed(name, section, alt, html)
        print(f"{out.relative_to(HERE.parent)}  {out.stat().st_size / 1024:.0f} KB")
    PAGE.write_text(html)


if __name__ == "__main__":
    main()
