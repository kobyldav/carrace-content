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

## Second version, 26 December (on `circuits-2025`, not published yet)
Road, kerbs, racing line and pit lane are point for point those of the published packages, so lap times and the career stay valid.
- `tools/detail.py`: the branches of each circuit that the grand prix lap leaves out (43 pieces, 12.2 km: short cuts, longer layouts, kart track at Jinlin, drag strip at Rimal Sands) with lines, kerbs and guardrails.
- Numbers of the turns, marshal posts and pit boards, names painted on the ground, orange humps in slow bends, photographers, spectators on hills, trees and lamps along the streets, small woods at Jinlin.
- Six more stands; stands that would reach the road are left out.
- Fixed: broken lines in the pit lanes, wavy guardrail at Tsubaki, boughs like spikes in the trees, the circuit's name twice above each other on fences, coloured fields in the deserts.
- `tools/test_race.gd` runs races without a screen: 480 s with forced stops on all six, 48 stops in, 47 out, one car still inside at the end; nobody stood outside the pits. Versions 31004 and 31005 race on all six and have their pits.

Load at 13 cockpit points, fewest shadows, published -> second version (not comparable with the table below, which has more shadows):

| Key | Draw calls mean | peak | Primitives peak | Package |
| --- | --- | --- | --- | --- |
| track-steinfeld | 518 -> 546 | 702 -> 746 | 317k -> 338k | 15.0 MB |
| track-valbrume | 546 -> 562 | 834 -> 845 | 554k -> 553k | 20.9 MB |
| track-rimal | 513 -> 536 | 746 -> 777 | 374k -> 411k | 15.0 MB |
| track-tsubaki | 577 -> 593 | 855 -> 881 | 505k -> 528k | 20.4 MB |
| track-lagoon | 513 -> 543 | 757 -> 814 | 336k -> 385k | 13.9 MB |
| track-jinlin | 559 -> 586 | 866 -> 872 | 494k -> 562k | 19.7 MB |

## Steinfeld Ring, surroundings corrected, 28 December, NOT published, waits for approval

- Compared with the 18 pictures of an Assetto Corsa skin pack that David supplied. The pack has no 3D model, so shape, heights and camber could not be measured from it. Nothing from it is in the package.
- `"steel": True` in the spec: bare guardrails and straight galvanised fence posts instead of painted walls, closed gantries, grey lamp posts, white marshal posts.
- Dark pit building with window boxes (`"style": "boxes"`), glass hall above the main stand (`"lounge"`), bull and arch at their real size, darker spruces, stones and bushes on the slope outside turn 3, one even slope inside turn 3 (`"hillsides"`).
- Road and racing line are the same as in the published package (fast_lane.ai is identical), so the career goals stay valid.
- Load at 9 cockpit points, published -> new: draws 515 -> 517 (max 737 -> 743), triangles 198k -> 197k; 16.1 MB.
- Still estimated: camber, bumps.

## Third version, 28 December, published the same day after approval: measured against the real circuits
- `maps/<key>.measured.json` holds what was measured: both road edges every 4 m, height every 8 m, kerbs, run-off surfaces, barriers with their kind, stands. `tools/measured.py` explains the format, the builder prefers it to the estimates.
- Middle of the road, ours / official: Steinfeld 4300 / 4326 m, Rimal Sands 5412 / 5412, Azure Marina 5279 / 5281, Jinlin 5442 / 5451, Tsubaki 5804 / 5807 (the builder prints the shorter racing line).
- Races on a computer: newest version with two forced stops per rival, versions 31004 and 31005 without; four rivals on each of the six circuits, nobody stuck.
- Lap times differ from the published packages, so the car career needs new targets.
- Still estimates: camber except at Valbrume, how the buildings look, pit buildings; trees stand in woods of the map, not one by one.

Load at 12 cockpit points, fewest shadows, published -> third version:

| Key | Draw calls mean | peak | Primitives mean | peak | Package |
| --- | --- | --- | --- | --- | --- |
| track-steinfeld | 534 -> 546 | 719 -> 704 | 181k -> 222k | 319k -> 375k | 16.4 MB |
| track-valbrume | 529 -> 559 | 804 -> 857 | 269k -> 279k | 510k -> 530k | 21.8 MB |
| track-rimal | 547 -> 581 | 765 -> 794 | 259k -> 320k | 414k -> 506k | 18.2 MB |
| track-lagoon | 502 -> 537 | 829 -> 923 | 185k -> 220k | 381k -> 490k | 16.0 MB |
| track-jinlin | 515 -> 553 | 727 -> 787 | 243k -> 284k | 404k -> 470k | 20.3 MB |
| track-tsubaki | 562 -> 600 | 849 -> 878 | 240k -> 272k | 507k -> 569k | 21.7 MB |

## Fourth version, 29 December, NOT published, waits for approval: three circuits rebuilt after complete reference maps

Steinfeld Ring, Rimal Sands and Azure Marina were measured again on complete maps that may be used for measuring. All models and pictures in the packages are our own.

- Measured: white lines, heights, camber, bumps, run-off and paint, barriers, stands, masts, trees, props; at Azure Marina also the harbour, jetties and yachts. Camber is no longer an estimate on these three.
- Azure Marina keeps the 2025 route. The reference has the route from before 2021, so the north hairpin (lap 1104 to 1248) and the long left at the marina (3484 to 3792) still come from aerial pictures.
- Painted patterns, lettering and boards are our own designs in the measured places.
- The pit lanes follow the reference as well (`lane_at`); the way in at Steinfeld Ring had been about 6 m off. The game drops a whole pit lane when two of its points lie closer than 2 m, so the builder keeps them 2.6 m apart.
- Checked on a computer: nothing on the road, no dips, sponsor boards visible, races with rivals and pit stops in three game versions. Not on a phone.

| Circuit | Draw calls mean / peak | Triangles mean / peak | Package |
| --- | --- | --- | --- |
| track-steinfeld | 590 / 831 | 298k / 470k | 19.1 MB |
| track-rimal | 633 / 916 | 336k / 587k | 20.4 MB |
| track-lagoon | 614 / 925 | 370k / 600k | 20.8 MB |

29 December, published the same day:
- `tools/trackside.py` builds what stands and lies beside the road: measured gantries and footbridges, foam blocks, distance boards, DRS signs and lines, pictures painted on the ground. `tools/signage.py` holds the places for the three circuits. Every picture is a sponsor slot. Foam blocks and boards have no collision.
- Barriers beside the main straights stand where they do on the maps; rails between two roads (pit exit, harbour, hotel) are `pitwalls` in the measured files.
- The start line, pole side and height of the pit wall boards follow the maps too.
- Rows of boards may now be tall (`high`), `start_over` and measured start gantries both work.
- Open: at Azure Marina the barriers at the two places where the route differs still come from aerial pictures.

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
| Monza | track-verdano | Parco Verdano | 5748 m | 26.5 MB |
| Silverstone | track-aldermoor | Aldermoor | 5789 m | 18.0 MB |
| Monaco | track-helene | Port Helene | 3220 m | 12.2 MB |
| Interlagos | track-lagoverde | Lago Verde | 4220 m | 17.6 MB |

Built with `tools/build_more.py` from `tools/more_circuits.py`; own buildings are in `tools/places.py`.

- Checked on a computer: nothing on the road (tools/check_circuits.py), races with 7 rivals and a forced stop for each (all stopped and finished), loading and races of 5 rivals in game versions 31004 and 31005, night and rain views. Peak load seen in cockpit views: 933 draw calls and 658k primitives (Parco Verdano).
- Not checked: a phone, a person driving.
- Open: at Port Helene one rival touched the wall at the pit exit once (it went on and finished).
- Published on 26 December 2026.

## Second version: corrected against the real circuits, 28 December 2026
Published on 28 December 2026 (packages, pictures and catalog only; tools and measurements stay on this branch).
- Measured from aerial pictures: road edges, kerbs, run-off, barriers, stands, tree cover. Heights from timing telemetry, gaps filled from the terrain map. All of it is in `maps/<key>.measured.json`, read by `tools/measured.py`.
- Port Helene: the picture shows ordinary streets, so barriers, escape roads and stands follow descriptions of the race, not the picture.
- Checked on a computer: 7 rivals with a forced stop each finished on all four; 5 rivals finished in game versions 31004 and 31005.
- Still estimates: camber, small bumps, the look of buildings, and run-off at Aldermoor where clouds cover the picture.
- Not checked: a phone, a person driving.

## Third version: after reference maps, 29 December 2026 (NOT published)
Parco Verdano and Lago Verde rebuilt, Valle Cobrizo (Mexico City, `track-cobrizo`) new. All three were measured from maps whose makers allowed it; models and textures are our own, the maps themselves are never in this repository.
- Taken over: road edges, heights, camber, kerbs, painted ground, barriers, pit lanes, stands, buildings, trees.
- Lago Verde: the pit lane lay about 4 m beside its real place, which also made the step at the pit entry; now measured (`lane_at`, `pitwalls`).
- Checked on a computer: 7 rivals with a forced stop each and 10 rivals over two laps finished on all three without retirements; 5 rivals finished in game versions 31004 and 31005; no steps beside the road; every sponsor board can be seen.
- Known: at Valle Cobrizo one rival brushes a wall in the slow chicane during the pit race and goes on. Looks of buildings are simplified, and names of real companies are replaced by our boards.
- Not checked: a phone, a person driving.
