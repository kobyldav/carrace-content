"""Turn a package converted by the game into a downloadable item.

Usage: python tools/publish.py <items/key.json> <package from the game>

Writes the licence into the package, stores the final file in packages/ and
updates catalog.json. Commit both together.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = "https://raw.githubusercontent.com/kobyldav/carrace-content/main"
LICENSES = {"MIT", "CC0-1.0", "CC-BY-4.0"}
REQUIRED = {"tracks": {"track.json", "visual.glb", "physics.glb"}, "cars": {"car.json", "body.glb"}}
# GitHub refuses larger files.
MAX_BYTES = 95 * 1024 * 1024
FIXED_TIME = (2020, 1, 1, 0, 0, 0)


def main():
    item = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    package, output = Path(sys.argv[2]), ROOT / "packages"
    output.mkdir(exist_ok=True)
    key, kind = item["key"], item["kind"]
    if item["license"] not in LICENSES or not item["author"] or not item["source"].startswith("https://"):
        sys.exit("An item needs an author, a source and one of: " + ", ".join(sorted(LICENSES)))
    if not (ROOT / "licenses" / (key + ".txt")).is_file():
        sys.exit("Missing licenses/" + key + ".txt")
    extension = ".zip"
    if zipfile.is_zipfile(package):
        with zipfile.ZipFile(package) as z:
            files = {n: z.read(n) for n in z.namelist()}
        if not REQUIRED[kind] <= files.keys():
            sys.exit("Not a converted package: " + ", ".join(files))
        if kind == "tracks":
            meta = json.loads(files["track.json"])
            meta.update(key=key, name=item["title"], author=item["author"], source=item["source"], source_rights=item["license"])
            files["track.json"] = json.dumps(meta, sort_keys=True).encode()
        staged = output / (key + ".tmp")
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for name in sorted(files):
                z.writestr(zipfile.ZipInfo(name, FIXED_TIME), files[name], zipfile.ZIP_DEFLATED, 9)
        data = staged.read_bytes()
        staged.unlink()
    elif kind == "cars" and package.read_bytes()[:4] == b"glTF":
        data, extension = package.read_bytes(), ".glb"
    else:
        sys.exit("Unknown package format")
    digest = hashlib.sha256(data).hexdigest()
    name = f"{key}-{digest[:12]}{extension}"
    if len(data) > MAX_BYTES:
        sys.exit("Package is too large")
    preview = ROOT / "previews" / (key + ".jpg")
    if not preview.is_file():
        sys.exit("Missing previews/" + key + ".jpg")
    for old in output.glob(key + "-????????????.*"):
        old.unlink()
    (output / name).write_bytes(data)
    entry = {
        **item,
        "bytes": len(data),
        "sha256": digest,
        "url": f"{RAW}/packages/{name}",
        "preview": f"{RAW}/previews/{key}.jpg",
        # Tells a game that already has the item when its picture changed.
        "preview_id": hashlib.sha256(preview.read_bytes()).hexdigest()[:16],
    }
    path = ROOT / "catalog.json"
    catalog = json.loads(path.read_text("utf-8")) if path.is_file() else {"schema": 1, "items": []}
    catalog["items"] = sorted([i for i in catalog["items"] if i["key"] != key] + [entry], key=lambda i: i["key"])
    path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(output / name, len(data))


if __name__ == "__main__":
    main()
