# Carrace content

Cars and tracks that Apex Verity downloads on demand. The game reads `catalog.json`; the packages are in `packages/`.

## What may be here

Only work whose author allows anyone to copy, change and share it: MIT, CC0 1.0 or CC BY 4.0. Each item names its author, source and licence in `catalog.json`, and its licence text is in `licenses/`. Mods without such a licence do not belong here, even when they are free to download.

If you own something here and disagree with how it is used, open an issue and it will be taken down.

## Items

| Item | Author | Licence | Changes |
| --- | --- | --- | --- |
| Formula Racer | [vinish.dev](https://vinish.dev/free-3d-models/) | CC BY 4.0 | Turned to face the game's way, moving parts named, physics settings |
| GT Race Car | [vinish.dev](https://vinish.dev/free-3d-models/) | CC BY 4.0 | Turned to face the game's way, moving parts named, physics settings |
| Hanoi Street Circuit | [nothke](https://github.com/nothke/hanoi-track-ac) | MIT | Racing line, run-off surfaces, fence, kerb, barrier and ground textures |

## Adding an item

1. Import the original in the game, or run its importer, to get a converted package.
2. Add `items/<key>.json`, `licenses/<key>.txt` and `previews/<key>.jpg`.
3. Run `python tools/publish.py items/<key>.json <package>`.
4. Commit everything together, so the game never sees a missing file.

`tools/build_hanoi.py` rebuilds the Hanoi source archive. It needs `numpy`, `scipy`, `scikit-image` and `Pillow`.

`tools/build_vinish_cars.py` rebuilds both cars from the author's files.
