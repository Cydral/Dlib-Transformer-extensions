# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Draws the icons of the zone of notification of Albireo-Training in the folder of the resources:
tray.ico at rest, tray-busy.ico the second frame of a computation, tray-off.ico while the service
does not answer or the component is off, tray-update.ico when an update is ready or installs.

    python3 make_icons.py <resources folder> [<folder of previews>]

Each icon holds the sizes Windows asks at each scale of the display, from 16 pixels at 100 % to 64
pixels, each drawn on its own grid: the centers of the shapes fall on whole pixels and their
diameters are even, so that the edges of the 16 pixels stay sharp. A size is drawn 16 times larger
and reduced by the mean of each block of pixels. The icon is a tile filled to its edges, with the
colors of the icon of the programs (albireo-training.ico), a core and four nodes that the links of
the federation join; its light border keeps it apart from a dark taskbar, its dark fill from a
light one. The entries are 32-bit bitmaps with their mask, which every version of Windows reads.
The previews, when a folder is given, show each icon on a light and on a dark taskbar.
"""

import os
import struct
import sys

from PIL import Image, ImageDraw

SIZES = [16, 20, 24, 28, 32, 40, 48, 64]
SCALE = 16

STATES = {
    # tile top, tile bottom, border, link, node, node center, core, core center, glow
    "rest": ((0x24, 0x3A, 0x86), (0x12, 0x1C, 0x4A), (0x7D, 0x9C, 0xF0, 0xFF), (0xA9, 0xC8, 0xFF, 0xE0),
             (0x5C, 0x9D, 0xFF), (0xD6, 0xE7, 0xFF), (0xFF, 0xA6, 0x1E), (0xFF, 0xE3, 0xA6), None),
    "busy": ((0x2A, 0x45, 0x9E), (0x15, 0x22, 0x58), (0x9B, 0xB6, 0xFF, 0xFF), (0xD2, 0xE2, 0xFF, 0xF0),
             (0x9C, 0xC6, 0xFF), (0xFF, 0xFF, 0xFF), (0xFF, 0xB8, 0x3A), (0xFF, 0xF4, 0xD8), (0xFF, 0xC4, 0x4C, 0xB0)),
    "off": ((0x63, 0x69, 0x78), (0x47, 0x4C, 0x59), (0xA8, 0xAE, 0xBC, 0xFF), (0xC3, 0xC8, 0xD2, 0xB0),
            (0xB4, 0xBA, 0xC6), (0xE4, 0xE7, 0xEC), (0xD2, 0xD6, 0xDE), (0xF2, 0xF3, 0xF6), None),
}


def even(x):
    return max(2, 2 * int(round(x / 2.0)))


def geometry(s):
    """The shapes of size s, in pixels: the half side of the tile, its radius, the diameter of the core and of the
    nodes, the offset of a node from the center along each axis, the width of a link and of the border."""
    return {
        "radius": max(3.0, 0.2 * s),
        "core": even(0.36 * s),
        "node": even(0.24 * s),
        "offset": int(round(0.3 * s)),
        "link": max(1.0, 0.075 * s),
        "border": max(1.0, s / 32.0),
    }


def vertical_gradient(width, height, top, bottom):
    column = Image.new("RGBA", (1, height))
    for y in range(height):
        t = y / max(1, height - 1)
        column.putpixel((0, y), tuple(int(round(top[i] + (bottom[i] - top[i]) * t)) for i in range(3)) + (255,))
    return column.resize((width, height))


def circle(draw, cx, cy, d, fill):
    r = d / 2.0
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill)


def draw_state(s, state, badge):
    tile_top, tile_bottom, border, link, node, node_center, core, core_center, glow = STATES[state]
    g = geometry(s)
    k = SCALE
    big = s * k
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))

    # The tile, filled to the edges of the icon, with its border inside them.
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), radius=g["radius"] * k, fill=255)
    image.paste(Image.new("RGBA", (big, big), border), (0, 0), mask)
    inner = Image.new("L", (big, big), 0)
    b = g["border"] * k
    ImageDraw.Draw(inner).rounded_rectangle((b, b, big - 1 - b, big - 1 - b), radius=max(1.0, g["radius"] * k - b),
        fill=255)
    image.paste(vertical_gradient(big, big, tile_top, tile_bottom), (0, 0), inner)

    c = s / 2.0
    o = g["offset"]
    nodes = [(c - o, c - o), (c + o, c - o), (c + o, c + o), (c - o, c + o)]
    # The links, from the core to each node, and the glow of a computation, laid over the tile by their alpha.
    if glow:
        over = Image.new("RGBA", (big, big), (0, 0, 0, 0))
        circle(ImageDraw.Draw(over), c * k, c * k, (g["core"] + 2 * g["link"] + 2) * k, glow)
        image.alpha_composite(over)
    over = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(over)
    for (x, y) in nodes:
        draw.line((c * k, c * k, x * k, y * k), fill=link, width=int(round(g["link"] * k)))
    image.alpha_composite(over)
    draw = ImageDraw.Draw(image)
    for (x, y) in nodes:
        circle(draw, x * k, y * k, g["node"] * k, node + (255,))
        circle(draw, x * k, y * k, g["node"] * k * 0.45, node_center + (255,))
    circle(draw, c * k, c * k, g["core"] * k, core + (255,))
    circle(draw, c * k, c * k, g["core"] * k * 0.42, core_center + (255,))

    if badge:
        # An update: a green disc with a white arrow down, in the lower right corner, ringed by the dark of the tile.
        d = even(0.56 * s)
        bx = by = s - d / 2.0
        circle(draw, bx * k, by * k, (d + 2 * max(1.0, s / 16.0)) * k, tile_bottom + (255,))
        circle(draw, bx * k, by * k, d * k, (0x22, 0xB5, 0x63, 255))
        w = max(1.0, d * 0.16) * k
        top = (by - d * 0.28) * k
        tip = (by + d * 0.30) * k
        wing = d * 0.26 * k
        draw.line((bx * k, top, bx * k, tip - w * 0.5), fill=(255, 255, 255, 255), width=int(round(w)))
        draw.polygon([(bx * k - wing, tip - wing), (bx * k + wing, tip - wing), (bx * k, tip + w * 0.4)],
            fill=(255, 255, 255, 255))

    return image.resize((s, s), Image.Resampling.BOX)


def dib_entry(image):
    """A 32-bit bitmap of the icon format: its header, its pixels bottom up, then the mask of its transparent pixels."""
    w, h = image.size
    header = struct.pack("<IiiHHIIiiII", 40, w, 2 * h, 1, 32, 0, 0, 0, 0, 0, 0)
    pixels = bytearray()
    for y in range(h - 1, -1, -1):
        for x in range(w):
            r, g, b, a = image.getpixel((x, y))
            pixels += bytes((b, g, r, a))
    stride = ((w + 31) // 32) * 4
    mask = bytearray()
    for y in range(h - 1, -1, -1):
        row = bytearray(stride)
        for x in range(w):
            if image.getpixel((x, y))[3] == 0:
                row[x // 8] |= 0x80 >> (x % 8)
        mask += row
    return header + bytes(pixels) + bytes(mask)


def write_icon(path, images):
    entries = [dib_entry(i) for i in images]
    out = bytearray(struct.pack("<HHH", 0, 1, len(images)))
    offset = 6 + 16 * len(images)
    for image, data in zip(images, entries):
        w, h = image.size
        out += struct.pack("<BBBBHHII", w % 256, h % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    for data in entries:
        out += data
    with open(path, "wb") as f:
        f.write(out)


def preview(path, icons):
    """Each icon in each size, on a light and on a dark taskbar, then enlarged four times."""
    pad = 8
    width = sum(s + pad for s in SIZES) + pad
    rows = []
    for images in icons:
        for background in ((0xF3, 0xF3, 0xF3, 255), (0x20, 0x20, 0x20, 255)):
            row = Image.new("RGBA", (width, 64 + 2 * pad), background)
            x = pad
            for image in images:
                row.alpha_composite(image, (x, pad))
                x += image.size[0] + pad
            rows.append(row)
    sheet = Image.new("RGBA", (width, sum(r.size[1] for r in rows)))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.size[1]
    sheet.resize((sheet.size[0] * 4, sheet.size[1] * 4), Image.Resampling.NEAREST).save(path)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: make_icons.py <resources folder> [<folder of previews>]")
    folder = sys.argv[1]
    icons = {
        "tray.ico": [draw_state(s, "rest", False) for s in SIZES],
        "tray-busy.ico": [draw_state(s, "busy", False) for s in SIZES],
        "tray-off.ico": [draw_state(s, "off", False) for s in SIZES],
        "tray-update.ico": [draw_state(s, "rest", True) for s in SIZES],
    }
    for name, images in icons.items():
        write_icon(os.path.join(folder, name), images)
    if len(sys.argv) == 3:
        preview(os.path.join(sys.argv[2], "tray-preview.png"), list(icons.values()))


if __name__ == "__main__":
    main()
