"""Check sponsors/list.json and publish it for the game.

Usage: python tools/publish_sponsors.py

Writes sponsors/live.json, sponsors/live/*.webp and sponsors/SLOTS.md. When
something is wrong it lists every problem and changes nothing, so the game
keeps the last good list. Needs Pillow.
"""
import datetime
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "sponsors"
# Shape: (file size the game gets, smallest upload)
SHAPES = {"8:1": ((2048, 256), 1024), "4:1": ((1024, 256), 768), "1:1": ((512, 512), 384)}
KNOWN = {"name", "from", "until", "where", "pictures"}
MAX_PICTURE = 1024 * 1024
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
SLOT = re.compile(r"[a-z0-9_]+")
Image.MAX_IMAGE_PIXELS = 64_000_000


def read_circuits():
    """Every circuit in the catalogue with the boards its package declares."""
    circuits = {}
    for item in json.loads((ROOT / "catalog.json").read_text("utf-8"))["items"]:
        if item["kind"] != "tracks":
            continue
        with zipfile.ZipFile(ROOT / "packages" / item["url"].rsplit("/", 1)[1]) as package:
            meta = json.loads(package.read("track.json"))
        boards = {b["slot"]: b for b in meta.get("banners", []) if SLOT.fullmatch(b["slot"]) and b["shape"] in SHAPES}
        circuits[item["key"]] = {"title": item["title"], "boards": boards, "ready": meta.get("key") == item["key"]}
    # Circuits inside the game have no package here, their boards are listed by hand.
    for key, circuit in json.loads((FOLDER / "builtin.json").read_text("utf-8")).items():
        circuits[key] = {"title": circuit["title"], "boards": {b["slot"]: b for b in circuit["boards"]}, "ready": True}
    return circuits


def read_date(value, label, problems):
    if value == "":
        return ""
    try:
        if not DATE.fullmatch(value):
            raise ValueError
        datetime.date.fromisoformat(value)
    except (TypeError, ValueError):
        problems.append(f"{label}: write the date as 2027-01-31")
        return ""
    return value


def read_picture(name, shape, label, problems):
    path = FOLDER / "pictures" / str(name)
    if path.name != str(name) or not path.is_file():
        problems.append(f"{label}: sponsors/pictures/{name} is missing (capital letters matter)")
        return None
    try:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    except Exception:
        problems.append(f"{label}: {name} is not a readable PNG, JPG or WebP picture")
        return None
    size, smallest = SHAPES[shape]
    ratio = size[0] / size[1]
    if abs(image.width / image.height / ratio - 1) > 0.02:
        problems.append(f"{label}: {name} is {image.width}x{image.height}, a {shape} picture is {size[0]}x{size[1]}")
        return None
    if image.width < smallest:
        problems.append(f"{label}: {name} is too small, send {size[0]}x{size[1]}")
        return None
    # Boards are opaque; transparent parts become white.
    flat = Image.new("RGBA", image.size, "white")
    flat.alpha_composite(image)
    flat = flat.convert("RGB").resize(size, Image.LANCZOS)
    for quality in (90, 80, 70):
        output = io.BytesIO()
        flat.save(output, "WEBP", quality=quality, method=6)
        if output.tell() <= MAX_PICTURE:
            return output.getvalue()
    problems.append(f"{label}: {name} cannot be made small enough")
    return None


def check(source, circuits):
    problems, entries, files = [], [], {}
    if not isinstance(source, dict) or not isinstance(source.get("sponsors"), list):
        return ['list.json must look like {"sponsors": [ ... ]}'], [], {}
    for number, sponsor in enumerate(source["sponsors"], 1):
        if not isinstance(sponsor, dict) or not str(sponsor.get("name", "")).strip():
            problems.append(f"Sponsor {number}: the name is missing")
            continue
        label = str(sponsor["name"])
        for extra in sorted(sponsor.keys() - KNOWN):
            problems.append(f'{label}: unknown word "{extra}"; this file is public, keep prices and contacts elsewhere')
        start = read_date(sponsor.get("from", ""), label, problems)
        end = read_date(sponsor.get("until", ""), label, problems)
        if start and end and end < start:
            problems.append(f"{label}: it ends before it starts")
        pictures = sponsor.get("pictures")
        if not isinstance(pictures, dict) or not pictures:
            problems.append(f"{label}: add at least one picture")
            pictures = {}
        published = {}
        for shape, name in pictures.items():
            if shape not in SHAPES:
                problems.append(f'{label}: "{shape}" is not a shape, use {", ".join(SHAPES)}')
                continue
            data = read_picture(name, shape, label, problems)
            if data is not None:
                digest = hashlib.sha256(data).hexdigest()
                files[digest] = data
                published[shape] = {"sha256": digest, "bytes": len(data)}
        where = sponsor.get("where")
        if not isinstance(where, list) or not where:
            problems.append(f'{label}: "where" needs a list, for example ["all"]')
            where = []
        for place in where:
            circuit, _, slot = str(place).partition("/")
            if place == "all":
                continue
            if circuit not in circuits:
                problems.append(f'{label}: there is no circuit "{circuit}"')
            elif slot:
                board = circuits[circuit]["boards"].get(slot)
                if board is None:
                    problems.append(f'{label}: {circuit} has no board "{slot}", see SLOTS.md')
                elif board["shape"] not in pictures:
                    problems.append(f'{label}: {place} is {board["shape"]} and that picture is missing')
        entries.append({"name": label, "from": start, "until": end, "where": where, "pictures": published})
    # One board is sold to one sponsor at a time.
    holders = {}
    for entry in entries:
        for place in entry["where"]:
            if "/" not in str(place):
                continue
            for other in holders.get(place, []):
                if (not other["until"] or entry["from"] <= other["until"]) and (not entry["until"] or other["from"] <= entry["until"]):
                    problems.append(f'{place} is sold to both {other["name"]} and {entry["name"]} at the same time')
            holders.setdefault(place, []).append(entry)
    return problems, entries, files


def slots_page(circuits, entries):
    lines = [
        "# Boards for sponsors",
        "",
        "Written by `tools/publish_sponsors.py`, do not edit by hand. Put the name in the first column into `where` in `list.json`.",
        "A board without its own sponsor shows whoever has the whole circuit or `all`, otherwise a neutral picture.",
    ]
    for key, circuit in sorted(circuits.items()):
        if not circuit["boards"]:
            continue
        lines += ["", f'## {circuit["title"]} (`{key}`)', "", "| Board | Shape | Place | Sold to |", "| --- | --- | --- | --- |"]
        for slot, board in sorted(circuit["boards"].items()):
            place = f"{key}/{slot}"
            sold = [f'{e["name"]} ({e["from"] or "now"} to {e["until"] or "no end"})' for e in entries if place in e["where"]]
            lines.append(f'| `{place}` | {board["shape"]} | {str(board.get("place", "")).replace("|", "/")} | {", ".join(sold).replace("|", "/")} |')
    if len(lines) == 4:
        lines += ["", "No circuit in the catalogue has boards yet."]
    return "\n".join(lines) + "\n"


def main():
    circuits = read_circuits()
    for key, circuit in circuits.items():
        if circuit["boards"] and not circuit["ready"]:
            sys.exit(f'{key}: track.json needs "key": "{key}", publish the circuit again')
    try:
        source = json.loads((FOLDER / "list.json").read_text("utf-8-sig"))
    except json.JSONDecodeError as error:
        sys.exit(f"sponsors/list.json, line {error.lineno}: a comma, quote or bracket is missing or extra near here")
    problems, entries, files = check(source, circuits)
    if problems:
        sys.exit("Nothing was published:\n- " + "\n- ".join(problems))
    live = FOLDER / "live"
    live.mkdir(exist_ok=True)
    for digest, data in files.items():
        (live / f"{digest}.webp").write_bytes(data)
    for old in live.glob("*.webp"):
        if old.stem not in files:
            old.unlink()
    (FOLDER / "live.json").write_text(json.dumps({"schema": 1, "sponsors": entries}, indent=2, ensure_ascii=False) + "\n", "utf-8")
    (FOLDER / "SLOTS.md").write_text(slots_page(circuits, entries), "utf-8")
    print(f"Published {len(entries)} sponsors, {len(files)} pictures")


if __name__ == "__main__":
    main()
