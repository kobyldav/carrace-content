"""Bring approved advertising orders from the web shop into sponsors/list.json.

Usage: python tools/take_shop_orders.py [--check]

An entry from the shop is known by its pictures, objednavka-<number>-<shape>,
with a number at the end for the second and further advertisements of one order;
entries written by hand are never touched. An order that is cancelled or over
disappears from the list again. An order that does not fit, for example because
its place was sold by hand, is left out with a warning and the others go on.

With --check it only says whether anything changed and needs neither Pillow nor
the packages. Run tools/publish_sponsors.py afterwards.
"""
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

SHOP = os.environ.get("SHOP_URL", "https://apex-verity-reklama.nasa12omg.workers.dev")
FOLDER = Path(__file__).resolve().parent.parent / "sponsors"
OURS = re.compile(r"objednavka-\d+-(8x1|4x1|1x1)(-\d{1,2})?")
MOST = 2 * 1024 * 1024


def fetch(path):
    request = urllib.request.Request(SHOP + path, headers={"User-Agent": "sponsor-list"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        data = answer.read(MOST + 1)
        if len(data) > MOST:
            raise ValueError(f"{path} is too large")
        return data, answer.headers.get("content-type", "")


def names(entry):
    return {str(name).rsplit(".", 1)[0] for name in entry.get("pictures", {}).values()}


def from_shop(entry):
    return isinstance(entry, dict) and bool(names(entry)) and all(OURS.fullmatch(n) for n in names(entry))


def plain(entry):
    """The entry without file endings, to compare it with the shop."""
    return {**entry, "pictures": {shape: str(name).rsplit(".", 1)[0] for shape, name in entry["pictures"].items()}}


def main():
    try:
        orders = json.loads(fetch("/api/game")[0])["orders"]
    except (OSError, ValueError, KeyError) as error:
        # The next run comes in a quarter of an hour, so an outage is no reason for an alarm.
        print(f"::warning::The shop does not answer: {error}", file=sys.stderr)
        print("changed=false")
        return
    for order in orders:
        if set(order) != {"name", "from", "until", "where", "pictures"} or not from_shop(order):
            sys.exit("The shop sent something unexpected, nothing was changed")
    source = json.loads((FOLDER / "list.json").read_text("utf-8-sig"))
    before = source["sponsors"]
    held = {json.dumps(plain(e), sort_keys=True): e for e in before if from_shop(e)}
    changed = set(held) != {json.dumps(o, sort_keys=True) for o in orders}
    if "--check" in sys.argv:
        print(f"changed={str(changed).lower()}")
        return

    import publish_sponsors

    circuits, cars = publish_sponsors.read_circuits(), publish_sponsors.read_cars()
    after = [e for e in before if not from_shop(e)]
    for order in orders:
        entry, new = held.get(json.dumps(order, sort_keys=True)), []
        if entry is None:
            entry = {**order, "pictures": {}}
            for shape, name in order["pictures"].items():
                data, kind = fetch("/api/game/" + name)
                file = FOLDER / "pictures" / (name + (".png" if kind == "image/png" else ".jpg"))
                file.write_bytes(data)
                new.append(file)
                entry["pictures"][shape] = file.name
        # Problems that the list had before are not the fault of this order.
        old = set(publish_sponsors.check({"sponsors": after}, circuits, cars)[0])
        problems = [p for p in publish_sponsors.check({"sponsors": [*after, entry]}, circuits, cars)[0] if p not in old]
        if problems:
            print("::warning::Left out: " + "; ".join(problems).replace("\n", " "))
            for file in new:
                file.unlink()
        else:
            after.append(entry)
    used = {name for e in after for name in e.get("pictures", {}).values()}
    for file in (FOLDER / "pictures").iterdir():
        if OURS.fullmatch(file.stem) and file.name not in used:
            file.unlink()
    if after != before:
        source["sponsors"] = after
        (FOLDER / "list.json").write_text(json.dumps(source, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"{sum(map(from_shop, after))} of {len(orders)} orders from the shop are in the list")


if __name__ == "__main__":
    main()
