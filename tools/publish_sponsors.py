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
SLOT = re.compile(r"[a-z0-9_-]+")
Image.MAX_IMAGE_PIXELS = 64_000_000


def read_builtin(cars):
    """Circuits or cars inside the game. They have no package here, their places are listed by hand."""
    found = {}
    for key, item in json.loads((FOLDER / "builtin.json").read_text("utf-8")).items():
        if key.startswith("car-") == cars:
            found[key] = {"title": item["title"], "boards": {b["slot"]: {**b, "number": n} for n, b in enumerate(item["boards"], 1)}, "ready": True}
    return found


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
    circuits.update(read_builtin(False))
    return circuits


def read_cars():
    """Every car in the catalogue that declares places for logos."""
    cars = {}
    for item in json.loads((ROOT / "catalog.json").read_text("utf-8"))["items"]:
        path = ROOT / "packages" / item["url"].rsplit("/", 1)[1]
        if item["kind"] != "cars" or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as package:
            meta = json.loads(package.read("car.json"))
        rows = meta.get("sponsor_places", {}).get("banners", [])
        boards = {b["slot"]: {**b, "number": n} for n, b in enumerate(rows, 1) if SLOT.fullmatch(b["slot"]) and b["shape"] in SHAPES}
        if boards:
            cars[item["key"]] = {"title": item["title"], "boards": boards, "ready": "car-" + str(meta.get("key", "")).removeprefix("car-") == item["key"]}
    cars.update(read_builtin(True))
    return cars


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


def small_file(image, name, label, problems):
    for quality in (90, 80, 70):
        output = io.BytesIO()
        image.save(output, "WEBP", quality=quality, method=6)
        if output.tell() <= MAX_PICTURE:
            return output.getvalue()
    problems.append(f"{label}: {name} cannot be made small enough")
    return None


def read_picture(name, shape, label, problems):
    """The picture for boards, and for cars the same one with its transparent ground if it has any."""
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
    board = small_file(flat.convert("RGB").resize(size, Image.LANCZOS), name, label, problems)
    clear = small_file(image.resize(size, Image.LANCZOS), name, label, problems) if image.getextrema()[3][0] < 250 else None
    return board and (board, clear)


def check(source, circuits, cars):
    problems, entries, files = [], [], {}
    places = {**circuits, **cars}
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
        where = sponsor.get("where")
        on_cars = isinstance(where, list) and any(str(p) == "cars" or str(p).startswith("car-") for p in where)
        for shape, name in pictures.items():
            if shape not in SHAPES:
                problems.append(f'{label}: "{shape}" is not a shape, use {", ".join(SHAPES)}')
                continue
            both = read_picture(name, shape, label, problems)
            if both is None:
                continue
            rows = []
            for data in both:
                if data is not None:
                    digest = hashlib.sha256(data).hexdigest()
                    rows.append({"sha256": digest, "bytes": len(data)})
                    if not rows[1:] or on_cars:
                        files[digest] = data
            published[shape] = rows[0]
            if rows[1:] and on_cars:
                published[shape]["clear"] = rows[1]
        if not isinstance(where, list) or not where:
            problems.append(f'{label}: "where" needs a list, for example ["all"]')
            where = []
        for place in where:
            circuit, _, slot = str(place).partition("/")
            if place in ("all", "cars"):
                continue
            if circuit not in places:
                problems.append(f'{label}: there is no circuit or car "{circuit}"')
            elif slot:
                board = places[circuit]["boards"].get(slot)
                if board is None:
                    problems.append(f'{label}: {circuit} has no place "{slot}", see SLOTS.md')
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


def slots_page(circuits, cars, entries):
    lines = [
        "# Places for sponsors",
        "",
        "Written by `tools/publish_sponsors.py`, do not edit by hand. Put the name from the column Board or Logo into `where` in `list.json`.",
        "A board without its own sponsor shows whoever has the whole circuit or `all`, otherwise a neutral picture.",
        "A place on a car without its own sponsor shows whoever has the whole car or `cars`, otherwise the bare paint.",
        "",
        "[Cars](#cars), [circuits](#circuits)",
        "",
        "# Cars",
    ]

    def sold(place):
        return ", ".join(f'{e["name"]} ({e["from"] or "now"} to {e["until"] or "no end"})' for e in entries if place in e["where"]).replace("|", "/")

    for key, car in sorted(cars.items()):
        lines += ["", f'## {car["title"]} (`{key}`)', ""]
        if (FOLDER / "cars" / f"{key}.jpg").is_file():
            lines += [f'![Numbered places on the {car["title"]}](cars/{key}.jpg)', ""]
        lines += ["| No. | Logo | Shape | Place | Sold to |", "| --- | --- | --- | --- | --- |"]
        for slot, board in car["boards"].items():
            lines.append(f'| {board["number"]} | `{key}/{slot}` | {board["shape"]} | {str(board.get("place", "")).replace("|", "/")} | {sold(key + "/" + slot)} |')
    lines += ["", "# Circuits"]
    for key, circuit in sorted(circuits.items()):
        if not circuit["boards"]:
            continue
        lines += ["", f'## {circuit["title"]} (`{key}`)', "", "| Board | Shape | Place | Sold to |", "| --- | --- | --- | --- |"]
        for slot, board in sorted(circuit["boards"].items()):
            place = f"{key}/{slot}"
            lines.append(f'| `{place}` | {board["shape"]} | {str(board.get("place", "")).replace("|", "/")} | {sold(place)} |')
    return "\n".join(lines) + "\n"


def main():
    circuits, cars = read_circuits(), read_cars()
    for key, circuit in {**circuits, **cars}.items():
        if circuit["boards"] and not circuit["ready"]:
            sys.exit(f'{key}: track.json or car.json needs "key": "{key}", publish it again')
    try:
        source = json.loads((FOLDER / "list.json").read_text("utf-8-sig"))
    except json.JSONDecodeError as error:
        sys.exit(f"sponsors/list.json, line {error.lineno}: a comma, quote or bracket is missing or extra near here")
    problems, entries, files = check(source, circuits, cars)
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
    (FOLDER / "SLOTS.md").write_text(slots_page(circuits, cars, entries), "utf-8")
    print(f"Published {len(entries)} sponsors, {len(files)} pictures")


if __name__ == "__main__":
    main()
