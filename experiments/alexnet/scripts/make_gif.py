"""Render assets/alexnet.gif: an animated diagram of the network, layer by layer.

    uv run python scripts/make_gif.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

S = 2                                    # draw at 2x, downsample for smooth edges
CY = 222
W, H = 1200, 460
BG, INK, MUTED = "#ffffff", "#1f2328", "#656d76"
IDLE, DONE, ACTIVE = "#d0d7de", "#8fb4ff", "#f76707"
EDGE = "#57606a"

# name, spatial size (0 for FC), channels / units, two-GPU split, caption
LAYERS = [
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


FONTS = ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def font(size: int):
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size * S)
    return ImageFont.load_default(size=size * S)  # lacks × and →


def geometry():
    """(x, face_height, thickness, depth) for each layer, laid out left to right."""
    blocks, x = [], 0.0
    for _, side, ch, _, _ in LAYERS:
        if side:
            h = 36 + 112 * math.sqrt(side / 224)
            t = 6 + 26 * (ch / 384) if ch > 3 else 4
            d = h * 0.42
        else:
            h, t, d = 40 + 22 * math.log2(ch / 500), 10, 8
        blocks.append([x, h, t, d])
        x += t + d + 40
    scale = (W - 120) / (x - 40)
    return [(60 + bx * scale, h, t * scale, d * scale) for bx, h, t, d in blocks]


def shade(hex_color: str, f: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(c * f))) for c in (r, g, b))


def draw_block(d: ImageDraw.ImageDraw, x, h, t, dep, color, split):
    cy = CY
    top, bot = cy - h / 2, cy + h / 2
    ox, oy = dep, -dep * 0.75
    p = lambda *pts: [(a * S, b * S) for a, b in pts]
    d.polygon(p((x, top), (x + t, top), (x + t + ox, top + oy), (x + ox, top + oy)),
              fill=shade(color, 1.08), outline=EDGE)
    d.polygon(p((x + t, top), (x + t + ox, top + oy), (x + t + ox, bot + oy), (x + t, bot)),
              fill=shade(color, 0.82), outline=EDGE)
    d.rectangle([x * S, top * S, (x + t) * S, bot * S], fill=color, outline=EDGE)
    if split:  # the paper's two-GPU halves
        d.line(p((x, cy), (x + t, cy), (x + t + ox, cy + oy)), fill=EDGE, width=S)


def frame(active: int, arrow_only: bool) -> Image.Image:
    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)
    d.text((60 * S, 24 * S), "AlexNet", font=font(30), fill=INK)
    d.text((205 * S, 36 * S), "Krizhevsky, Sutskever & Hinton, 2012 · 8 learned layers · 60M parameters",
           font=font(16), fill=MUTED)

    geo = geometry()
    for i, ((name, _, _, split, _), (x, h, t, dep)) in enumerate(zip(LAYERS, geo)):
        if i < active or (i == active and arrow_only):
            color = DONE
        elif i == active:
            color = ACTIVE
        else:
            color = IDLE
        if active > len(LAYERS) - 1:
            color = DONE
        draw_block(d, x, h, t, dep, color, split)
        label_color = ACTIVE if i == active and not arrow_only else MUTED
        d.text(((x + t / 2) * S, 335 * S), name, font=font(14), fill=label_color, anchor="mt")
        if i + 1 < len(geo):
            nx = geo[i + 1][0]
            hot = i + 1 == active and arrow_only
            ax0, ax1 = (x + t + dep + 4) * S, (nx - 4) * S
            if ax1 > ax0:
                d.line([(ax0, CY * S), (ax1, CY * S)], fill=ACTIVE if hot else EDGE, width=(3 if hot else 1) * S)
                d.polygon([(ax1, CY * S), (ax1 - 7 * S, (CY - 4) * S), (ax1 - 7 * S, (CY + 4) * S)],
                          fill=ACTIVE if hot else EDGE)

    if active < len(LAYERS):
        caption = LAYERS[active][4]
    else:
        caption = "Prediction: the softmax over 1,000 classes · top-5 error 18.2% on ILSVRC-2012 val (1 CNN)"
    d.rounded_rectangle([60 * S, 380 * S, (W - 60) * S, 430 * S], radius=10 * S, fill="#f6f8fa", outline=IDLE)
    d.text((W / 2 * S, 405 * S), caption, font=font(18), fill=INK, anchor="mm")
    return img.resize((W, H), Image.LANCZOS)


def main() -> None:
    frames, durations = [], []
    for i in range(len(LAYERS)):
        if i:
            frames.append(frame(i, arrow_only=True))
            durations.append(250)
        frames.append(frame(i, arrow_only=False))
        durations.append(1300)
    frames.append(frame(len(LAYERS), arrow_only=False))
    durations.append(2600)

    sheet = Image.new("RGB", (W, H * 3))
    for k, f in enumerate([frames[1], frames[len(frames) // 2], frames[-1]]):
        sheet.paste(f, (0, H * k))
    palette = sheet.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out = Path(__file__).resolve().parent.parent / "assets" / "alexnet.gif"
    out.parent.mkdir(exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{out} ({out.stat().st_size / 1024:.0f} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
