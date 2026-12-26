# Six grand prix circuits, 2025 look

Work on branch `circuits-2025`. Nothing here is published: `main` and `catalog.json` still hold the old packages.
Deadline 26 December 2026, 11:00 Prague.

| Real circuit | Key | Name | State |
| --- | --- | --- | --- |
| Red Bull Ring | track-steinfeld | Steinfeld Ring | complete, rounds 3-17 |
| Spa-Francorchamps | track-valbrume | Valbrume | complete, rounds 3-17 |
| Bahrain | track-rimal | Rimal Sands | complete, rounds 3-17 |
| Suzuka | track-tsubaki | Tsubaki | complete, rounds 3-17 |
| Yas Marina | track-lagoon | Azure Marina | complete, rounds 3-17 |
| Shanghai | track-jinlin | Jinlin | complete, rounds 3-17 |

Build: `python3 tools/build_real_circuits.py <Rowan Park GLB> <out folder> <key>`; data per circuit in `tools/real_circuits.py`, parts in `tools/venue.py` and `tools/scenery.py`.
Check a package: `python3 tools/check_circuits.py <zip ...>` (things on the road, steps beside it).
Publish after approval: `python3 tools/publish.py items/<key>.json <package>` for each key, then `tools/publish_sponsors.py`.

## Done
- Shared parts: calm asphalt, tyre marks, soil and sand edges, raked gravel, own broadleaf trees and spruces, wood edges, marshals, cameras, crowds, service roads, painted boards, fences outside the bends, tractors and ambulances, camps.
- Landmarks: bull with an open view, Ferris wheel, pagoda, temples, tower, hotel, yachts, covered pit exit, indoor park, churches, skylines, old pits at Valbrume, team pavilions at Jinlin, oil pumps and dunes at Rimal Sands.
- Own pit building per circuit with furnished garages, lit windows at night, distant hills, own grass colour per circuit.
- Banking: 5 degrees in turn 9 of Azure Marina as published, negative camber under its hotel; the other values are estimates. Road width differs along the lap, also estimated.
- Tsubaki: rivals drive in game versions 31004 and 31005 again (ground at the bridge ends lies below the road).
- Items, licences and preview pictures for all six.

## Quality against Singapore
- Level or better: run-off, kerbs, boards, stands, trees, landmarks, distant scenery.
- Below: signs and small print at the roadside are repeated more often; no photographed textures.

## Open
- Nothing was tried on a phone.
- The pit exit of Azure Marina runs beside turn 1 under a cover, not below the road.
- Rivals are slow in hairpins on every circuit, Singapore included.

## Next
1. Final races, draw calls and triangles for all six, both older game versions.
2. New preview pictures from the final packages.
