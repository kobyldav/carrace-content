# Six grand prix circuits, 2025 look

Work on branch `circuits-2025`. Nothing here is published: `main` and `catalog.json` still hold the old packages.
Deadline 26 December 2026, 11:00 Prague.

| Real circuit | Key | Name | State |
| --- | --- | --- | --- |
| Red Bull Ring | track-steinfeld | Steinfeld Ring | complete, reviewed in rounds 3-7, raced |
| Spa-Francorchamps | track-valbrume | Valbrume | complete, reviewed in rounds 3-7, raced |
| Bahrain | track-rimal | Rimal Sands | complete, reviewed in rounds 3-6, raced |
| Suzuka | track-tsubaki | Tsubaki | complete, reviewed in rounds 3-6, raced |
| Yas Marina | track-lagoon | Azure Marina | complete, reviewed in rounds 3-6, raced |
| Shanghai | track-jinlin | Jinlin | complete, reviewed in rounds 3-6, raced |

The races ran before the new spruces and wood edges; they have to be repeated on the final packages.

Build: `python3 tools/build_real_circuits.py <Rowan Park GLB> <out folder> <key>`; data per circuit in `tools/real_circuits.py`, parts in `tools/venue.py` and `tools/scenery.py`.

## Done
- Shared parts: calm asphalt, own broadleaf trees and spruces, wood edges, marshals, cameras, crowds, service roads, painted boards.
- Landmarks: bull, Ferris wheel, pagoda, temples, tower, hotel, yachts, covered pit exit, indoor park, churches, skylines.
- Own pit building per circuit, lit windows at night, distant hills.
- Far cars and palms simplified; heaviest view about 0.8 million primitives, as in Singapore.

## Open
- Nothing was tried on a phone.
- The pit exit of Azure Marina runs beside turn 1 under a cover, not below the road.
- Rivals are slow in hairpins on every circuit, Singapore included.

## Next
1. Round 7: Bahrain, Shanghai, Red Bull Ring.
2. Final races, draw calls and triangles for all six.
3. Items and preview pictures, so that publishing is one step after approval.
