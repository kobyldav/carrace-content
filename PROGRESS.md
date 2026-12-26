# Six grand prix circuits, 2025 look

Work on branch `circuits-2025`. Nothing here is published: `main` and `catalog.json` still hold the old packages.
Deadline 26 December 2026, 11:00 Prague.

| Real circuit | Key | Name | State |
| --- | --- | --- | --- |
| Red Bull Ring | track-steinfeld | Steinfeld Ring | complete first version |
| Spa-Francorchamps | track-valbrume | Valbrume | complete first version, raced |
| Bahrain | track-rimal | Rimal Sands | complete first version, raced |
| Suzuka | track-tsubaki | Tsubaki | complete first version, raced |
| Yas Marina | track-lagoon | Azure Marina | complete first version, raced |
| Shanghai | track-jinlin | Jinlin | complete first version |

Build: `python3 tools/build_real_circuits.py <Rowan Park GLB> <out folder> <key>`; data per circuit in `tools/real_circuits.py`, parts in `tools/venue.py`.

## Next
1. Shared parts: asphalt, trees, buildings, life behind the barriers, skylines.
2. Landmarks of each circuit.
3. Look at cockpit pictures round every lap, compare with Singapore, fix the weakest spots.
4. Race every final package in the game and measure draw calls and triangles.
