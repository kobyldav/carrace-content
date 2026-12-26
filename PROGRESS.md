# Six grand prix circuits, 2025 look

Built on branch `circuits-2025`. All six were published to `main` on 26 December 2026 after approval.

| Real circuit | Key | Name | State |
| --- | --- | --- | --- |
| Red Bull Ring | track-steinfeld | Steinfeld Ring | complete, rounds 3-25 |
| Spa-Francorchamps | track-valbrume | Valbrume | complete, rounds 3-25 |
| Bahrain | track-rimal | Rimal Sands | complete, rounds 3-25 |
| Suzuka | track-tsubaki | Tsubaki | complete, rounds 3-25 |
| Yas Marina | track-lagoon | Azure Marina | complete, rounds 3-25 |
| Shanghai | track-jinlin | Jinlin | complete, rounds 3-25 |

Build: `python3 tools/build_real_circuits.py <Rowan Park GLB> <out folder> <key>`; data per circuit in `tools/real_circuits.py`, parts in `tools/venue.py` and `tools/scenery.py`.
Check a package: `python3 tools/check_circuits.py <zip ...>` (things on the road, steps beside it).
Publish after approval: `python3 tools/publish.py items/<key>.json <package>` for each key, then `tools/publish_sponsors.py`.

## Done
- Shared parts: calm asphalt, tyre marks, soil and sand edges, raked gravel, own broadleaf trees and spruces, wood edges, marshals, cameras, crowds, service roads, painted boards, fences outside the bends, tractors and ambulances, camps.
- Landmarks: bull with an open view, Ferris wheel, pagoda, temples, tower, hotel, yachts, pit exit tunnel below turn 1, indoor park, churches, skylines, old pits at Valbrume, team pavilions at Jinlin, oil pumps and dunes at Rimal Sands.
- Own pit building per circuit with furnished garages, lit windows at night, distant hills, own grass colour per circuit.
- Banking: 5 degrees in turn 9 of Azure Marina as published, negative camber under its hotel; the other values are estimates. Road width differs along the lap, also estimated.
- Tsubaki: rivals drive in game versions 31004 and 31005 again (ground at the bridge ends lies below the road).
- Bends: even curvature instead of the map's corner points, hairpins with a real inside radius (`fair`, `tightest`).
- Azure Marina: the pit exit dives below the track through a lit tunnel (`underpass`); rivals drive through it after their stops.
- Barriers stand on the built ground everywhere; stretches had sunk into the grass, up to 2.4 m at Tsubaki 4200-4350.
- Pit lanes stay below 11-13 percent; rivals used to jam in Valbrume's entry (`even_entry`).
- Printed wall patterns per circuit, boards on Tsubaki's bridge, cherry trees in blossom at Tsubaki.
- Items, licences and preview pictures for all six.

## Quality against Singapore
- Level or better: run-off, kerbs, boards, stands, trees, landmarks, distant scenery.
- Below: signs and small print at the roadside are repeated more often; no photographed textures.

## Final checks, 26 December, on a computer
Four rivals each forced to stop in a race: all 24 came in and went out again, none stopped outside the pits, no script errors.
Game versions 31004 and 31005 load all six and rivals drive. Nothing stands on the road except one kerb corner at Valbrume 3140 m.

Races of eight minutes of play passed on all six. Afterwards all four rivals once stood still in the pits of Valbrume and once in Azure Marina.
At Valbrume the cause is the test: the player's car, left alone on the sloping grid, rolled down to the pit entry and blocked it. At Azure Marina two rivals touched side by side while leaving the pits and held up the others: see Open.

Load at 13 cockpit points per lap, fast look (Singapore: 434-1115 draw calls, 240k-810k primitives):

| Key | Draw calls mean / peak | Primitives mean / peak | Package |
| --- | --- | --- | --- |
| track-steinfeld | 526 / 705 | 446k / 648k | 13.9 MB |
| track-valbrume | 544 / 861 | 538k / 856k | 20.4 MB |
| track-rimal | 498 / 746 | 574k / 838k | 14.1 MB |
| track-tsubaki | 615 / 922 | 603k / 971k | 19.4 MB |
| track-lagoon | 509 / 788 | 466k / 675k | 12.7 MB |
| track-jinlin | 533 / 747 | 599k / 817k | 17.2 MB |

## Open
- Nothing was tried on a phone.
- Azure Marina: in 1 of 7 long races two rivals wedged together after their stops. Whether the pit lane's shape or the game's release rule causes it is not known.
- Laps are 1.2 to 2.4 percent shorter than the published lengths.
- Banking (except turn 9 of Azure Marina) and road widths are estimates.
- Tsubaki's triangle peak is above Singapore's.

## Next
1. Published 26 December 2026.
2. Adjust after a drive on a phone.

# Four more grand prix circuits (branch circuits-2025-more)

| Real circuit | Key | Name | Length | Package |
| --- | --- | --- | --- | --- |
| Monza | track-verdano | Parco Verdano | 5739 m | 23.7 MB |
| Silverstone | track-aldermoor | Aldermoor | 5794 m | 17.2 MB |
| Monaco | track-helene | Port Helene | 3229 m | 11.5 MB |
| Interlagos | track-lagoverde | Lago Verde | 4246 m | 16.1 MB |

Built with `tools/build_more.py` from `tools/more_circuits.py`; own buildings are in `tools/places.py`.

- Checked on a computer: nothing on the road (tools/check_circuits.py), races with 7 rivals and a forced stop for each (all stopped and finished), loading and races of 5 rivals in game versions 31004 and 31005, night and rain views. Peak load seen in cockpit views: 933 draw calls and 614k primitives (Parco Verdano).
- Not checked: a phone, a person driving.
- Open: at Port Helene one rival touched the wall at the pit exit once (it went on and finished); steps of up to 1.6 m behind the barrier where one street runs above another.
- Not in the live catalog on main.
