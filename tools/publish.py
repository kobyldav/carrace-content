"""Turn a package converted by the game into a downloadable item.

Usage: python tools/publish.py <items/key.json> <package from the game> <output folder>

Writes the licence into the package, stores the final file in the output
folder and updates catalog.json. Upload the file to the "content" release
under the printed name before pushing the catalog.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/kobyldav/carrace-content"
RAW = "https://raw.githubusercontent.com/kobyldav/carrace-content/main"
LICENSES = {"MIT", "CC0-1.0", "CC-BY-4.0"}
REQUIRED = {"tracks": {"track.json", "visual.glb", "physics.glb"}, "cars": {"car.json", "body.glb"}}
FIXED_TIME = (2020, 1, 1, 0, 0, 0)


def main():
    item = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    package, output = Path(sys.argv[2]), Path(sys.argv[3])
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
            meta.update(name=item["title"], author=item["author"], source=item["source"], source_rights=item["license"])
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
    (output / name).write_bytes(data)
    preview = ROOT / "previews" / (key + ".jpg")
    if not preview.is_file():
        sys.exit("Missing previews/" + key + ".jpg")
    entry = {
        **item,
        "bytes": len(data),
        "sha256": digest,
        "url": f"{REPOSITORY}/releases/download/content/{name}",
        "preview": f"{RAW}/previews/{key}.jpg",
    }
    path = ROOT / "catalog.json"
    catalog = json.loads(path.read_text("utf-8")) if path.is_file() else {"schema": 1, "items": []}
    catalog["items"] = sorted([i for i in catalog["items"] if i["key"] != key] + [entry], key=lambda i: i["key"])
    path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(output / name, len(data))


if __name__ == "__main__":
    main()
