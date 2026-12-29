"""Draw the country, its flag and the outline of the circuit on the preview pictures.

Usage: python tools/label_previews.py

Reads previews/plain/<key>.jpg and the racing line of the package in packages/,
writes previews/<key>.jpg. The game shows a picture as small as 140 x 80 and can
cut a sixth off its top and bottom, so everything stays large and near the middle.
Smaller than 1920 x 1080, games up to version 31005 replace the picture of a
circuit with their own view from above after the first drive.
Needs numpy and Pillow.
"""
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "tools" / "fonts"
COUNTRIES = {
    "track-steinfeld": "Austria",
    "track-valbrume": "Belgium",
    "track-rimal": "Bahrain",
    "track-tsubaki": "Japan",
    "track-lagoon": "Abu Dhabi",
    "track-jinlin": "China",
    "track-verdano": "Italy",
    "track-aldermoor": "Great Britain",
    "track-helene": "Monaco",
    "track-lagoverde": "Brazil",
    "track-cobrizo": "Mexico",
}
SCALE = 3  # layout is for 1280 x 720; drawn three times as large and scaled down for smooth edges
SIZE = (1920, 1080)


def star(x, y, radius, turn=0.0):
    angles = turn + np.arange(10) * np.pi / 5 - np.pi / 2
    reach = np.where(np.arange(10) % 2, radius * 0.382, radius)
    return [(x + r * np.cos(a), y + r * np.sin(a)) for a, r in zip(angles, reach)]


def flag(country, wide, high):
    image = Image.new("RGB", (wide, high), "white")
    draw = ImageDraw.Draw(image)
    if country == "Austria":
        draw.rectangle((0, 0, wide, high / 3), fill="#c8102e")
        draw.rectangle((0, high * 2 / 3, wide, high), fill="#c8102e")
    elif country == "Belgium":
        for i, colour in enumerate(("#000000", "#fdda24", "#ef3340")):
            draw.rectangle((wide * i / 3, 0, wide * (i + 1) / 3, high), fill=colour)
    elif country == "Bahrain":
        edge = [(wide * (0.40 if i % 2 else 0.27), high * i / 10) for i in range(11)]
        draw.polygon(edge + [(wide, high), (wide, 0)], fill="#ce1126")
    elif country == "Japan":
        r = high * 0.3
        draw.ellipse((wide / 2 - r, high / 2 - r, wide / 2 + r, high / 2 + r), fill="#bc002d")
    elif country == "Abu Dhabi":
        for i, colour in enumerate(("#00732f", "#ffffff", "#000000")):
            draw.rectangle((0, high * i / 3, wide, high * (i + 1) / 3), fill=colour)
        draw.rectangle((0, 0, wide / 4, high), fill="#ff0000")
    elif country == "China":
        draw.rectangle((0, 0, wide, high), fill="#ee1c25")
        unit = high / 20
        draw.polygon(star(5 * unit, 5 * unit, 3 * unit), fill="#ffff00")
        for x, y in ((10, 2), (12, 4), (12, 7), (10, 9)):
            draw.polygon(star(x * unit, y * unit, unit, np.arctan2(5 - y, 5 - x) + np.pi / 2), fill="#ffff00")
    elif country == "Italy":
        for i, colour in enumerate(("#008c45", "#f4f5f0", "#cd212a")):
            draw.rectangle((wide * i / 3, 0, wide * (i + 1) / 3, high), fill=colour)
    elif country == "Mexico":
        for i, colour in enumerate(("#006847", "#ffffff", "#ce1126")):
            draw.rectangle((wide * i / 3, 0, wide * (i + 1) / 3, high), fill=colour)
        x, y, r = wide / 2, high / 2, high * 0.15          # the arms, much simplified: a brown bird over a green wreath
        draw.arc((x - r, y - r, x + r, y + r), 10, 170, fill="#3f7d3a", width=max(int(high * 0.035), 1))
        draw.polygon([(x - r * 0.75, y - r * 0.55), (x - r * 0.1, y - r * 0.9), (x + r * 0.35, y - r * 0.55), (x + r * 0.7, y + r * 0.35), (x + r * 0.1, y + r * 0.15), (x - r * 0.25, y + r * 0.5), (x - r * 0.3, y - r * 0.1)], fill="#7a4a21")
    elif country == "Monaco":
        draw.rectangle((0, 0, wide, high / 2), fill="#ce1126")
    elif country == "Brazil":
        draw.rectangle((0, 0, wide, high), fill="#009739")
        draw.polygon([(wide * 0.085, high / 2), (wide / 2, high * 0.12), (wide * 0.915, high / 2), (wide / 2, high * 0.88)], fill="#fedd00")
        r = high * 0.25
        draw.ellipse((wide / 2 - r, high / 2 - r, wide / 2 + r, high / 2 + r), fill="#012169")
        draw.arc((wide / 2 - r * 2.1, high / 2 - r * 0.45, wide / 2 + r * 1.5, high / 2 + r * 3.1), 232, 312, fill="#ffffff", width=max(int(high * 0.045), 1))
    elif country == "Great Britain":
        draw.rectangle((0, 0, wide, high), fill="#012169")
        ends = [((0, 0), (wide, high)), ((0, high), (wide, 0))]
        for end in ends:
            draw.line(end, fill="#ffffff", width=int(high * 0.2))
        for end in ends:
            draw.line(end, fill="#c8102e", width=int(high * 0.07))
        for thick, colour in ((0.34, "#ffffff"), (0.2, "#c8102e")):
            half = high * thick / 2
            draw.rectangle((wide / 2 - half, 0, wide / 2 + half, high), fill=colour)
            draw.rectangle((0, high / 2 - half, wide, high / 2 + half), fill=colour)
    elif country == "Singapore":
        draw.rectangle((0, 0, wide, high / 2), fill="#ee2536")
        unit = high / 2
        for shift, colour in ((0, "#ffffff"), (0.17, "#ee2536")):
            x, r = unit * (0.62 + shift), unit * (0.37 if shift == 0 else 0.36)
            draw.ellipse((x - r, unit / 2 - r, x + r, unit / 2 + r), fill=colour)
        for turn in range(5):
            angle = turn * 2 * np.pi / 5 - np.pi / 2
            draw.polygon(star(unit * (0.98 + 0.2 * np.cos(angle)), unit * (0.52 + 0.2 * np.sin(angle)), unit * 0.095), fill="#ffffff")
    return image


def outline(key):
    """Racing line of the package seen from above, north up."""
    package = json.loads((ROOT / "catalog.json").read_text("utf-8"))["items"]
    name = next(i for i in package if i["key"] == key)["url"].rsplit("/", 1)[1]
    with zipfile.ZipFile(ROOT / "packages" / name) as z:
        data = z.read("fast_lane.ai")
    count = struct.unpack("<i", data[4:8])[0]
    points = np.array([struct.unpack("<3f", data[16 + 20 * i:28 + 20 * i]) for i in range(count)])
    return points[:, [0, 2]]


def label(picture, line, country, title):
    """The finished picture; line runs from the start in driving direction."""
    wide, high = 1280 * SCALE, 720 * SCALE
    picture = picture.resize((wide, high), Image.LANCZOS)
    shade = np.clip(1.25 - np.arange(wide) / (wide * 0.5), 0, 1) * 215
    picture.paste((8, 12, 20), (0, 0), Image.fromarray(np.tile(shade.astype(np.uint8), (high, 1))))
    draw = ImageDraw.Draw(picture)

    low, size = line.min(0), np.ptp(line, axis=0)
    box = np.array([64, 128, 484, 424]) * SCALE
    factor = min((box[2] - box[0]) / size[0], (box[3] - box[1]) / size[1])
    line = (line - low - size / 2) * factor + (box[:2] + box[2:]) / 2
    loop = [tuple(p) for p in np.vstack([line, line[:3]])]
    for colour, width in (("#0a0f18", 22 * SCALE), ("#ffffff", 12 * SCALE)):
        draw.line(loop, fill=colour, width=width)
        for x, y in loop:
            draw.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=colour)
    ahead = line[6] - line[0]
    across = np.array([-ahead[1], ahead[0]]) / np.hypot(*ahead) * 18 * SCALE
    draw.line([tuple(line[0] - across), tuple(line[0] + across)], fill="#ff3b30", width=9 * SCALE)

    x, y = 64 * SCALE, 462 * SCALE
    sign = flag(country, 126 * SCALE, 84 * SCALE)
    draw.rectangle((x - 4, y - 4, x + sign.width + 3, y + sign.height + 3), fill="#ffffff")
    picture.paste(sign, (x, y))
    bold = ImageFont.truetype(str(FONTS / "SairaSemiCondensed-Bold.ttf"), 64 * SCALE)
    small = ImageFont.truetype(str(FONTS / "SairaSemiCondensed-SemiBold.ttf"), 34 * SCALE)
    left = x + sign.width + 24 * SCALE
    draw.text((left, y + 40 * SCALE), country, font=bold, fill="white", anchor="lm", stroke_width=2 * SCALE, stroke_fill="#0a0f18")
    draw.text((left, y + 86 * SCALE), title, font=small, fill="#d5dbe5", anchor="lm", stroke_width=SCALE, stroke_fill="#0a0f18")
    return picture.resize(SIZE, Image.LANCZOS)


if __name__ == "__main__":
    for key, country in COUNTRIES.items():
        item = json.loads((ROOT / "items" / (key + ".json")).read_text("utf-8"))
        plain = Image.open(ROOT / "previews" / "plain" / (key + ".jpg")).convert("RGB")
        picture = label(plain, outline(key), country, item["title"].split(",")[0])
        picture.save(ROOT / "previews" / (key + ".jpg"), quality=88)
