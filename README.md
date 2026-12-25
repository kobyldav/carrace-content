# Carrace content

Cars and tracks that Apex Verity downloads on demand. The game reads `catalog.json`; the packages are in `packages/`.

## What may be here

Only work whose author allows anyone to copy, change and share it: MIT, CC0 1.0 or CC BY 4.0. Each item names its author, source and licence in `catalog.json`, and its licence text is in `licenses/`. Mods without such a licence do not belong here, even when they are free to download.

If you own something here and disagree with how it is used, open an issue and it will be taken down.

## Items

| Item | Author | Licence | Changes |
| --- | --- | --- | --- |
| GT3 Race Car 01 | [toddeppe](https://sketchfab.com/3d-models/race-car-01-7243b4952d4341ff96d2c5a9ff431238) | CC BY 4.0 | Renamed. Tyre maker and race event names removed, simplified for phones, wheels and steering wheel split off so they move, live mirrors and display added |
| Formula 26 | [Abu Saif](https://sketchfab.com/3d-models/2026-formula-1-car-900b2d93db1b4fd7bfce436067e25287) | CC BY 4.0 | Renamed. New livery and steering wheel, simplified for phones, scaled to race size, wheels split off so they move, live mirrors and display added. Drives like the game's own formula car |
| Rowan Park | [RCC Design](https://sketchfab.com/3d-models/realistic-race-track-rowan-park-434c19500bb5463bb87a67d4986ecaa3) | CC BY 4.0 | Full layout. Racing line, pit lane and driving surfaces added, asphalt darkened, two advertising boards replaced, simplified for phones |
| GP Formula | [Adam Hardy](https://sketchfab.com/3d-models/f1-dallara-gp208-9e0e706bb5344830b34c560f8819d636) | CC BY 4.0 | Renamed. Sponsor and tyre maker names removed, wheels and steering wheel split off so they move, textures compressed |
| Classic Racer | [Devekros](https://sketchfab.com/3d-models/classic-racing-car-9d1d8218772f402e8f928b0d516b5289) | CC BY 4.0 | Scaled to 4.2 m, wheels and steering wheel split off so they move, textures compressed |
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

`tools/build_sketchfab_cars.py` rebuilds GP Formula and Classic Racer. It needs `numpy` and `Pillow`.

`tools/build_detailed_cars.py` rebuilds GT3 Race Car 01 and Formula 26, `tools/build_rowan_park.py` rebuilds Rowan Park, each from the author's GLB. They need `numpy`, `scipy`, `Pillow` and `meshoptimizer`, the track also `networkx`.
