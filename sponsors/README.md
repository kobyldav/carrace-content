# Sponsor boards

The game shows these pictures on boards beside its circuits. Installed games read the list when their menu opens, so a change needs no new version. It can take a few minutes to arrive, and shows from the next race.

**Everything here is public**, also pictures of campaigns that have not started. Keep prices, contracts and contacts somewhere private.

## Add a sponsor

1. Upload the pictures to `pictures/` (Add file, Upload files). PNG, JPG or WebP:

   | Shape | Size | Boards |
   | --- | --- | --- |
   | `8:1` | 2048 x 256 | bridges over the track |
   | `4:1` | 1024 x 256 | boards beside the track |
   | `1:1` | 512 x 512 | towers |

2. Add the sponsor to `list.json`:

   ```json
   {
     "sponsors": [
       {
         "name": "Example Tyres",
         "from": "2027-01-01",
         "until": "2027-12-31",
         "where": ["track-rowan-park"],
         "pictures": {"8:1": "example-8x1.png", "4:1": "example-4x1.png"}
       }
     ]
   }
   ```

   - `where`: `"all"` is every circuit, `"track-rowan-park"` one whole circuit, `"track-rowan-park/bridge_1"` a single board. `"singapore"` is the circuit inside the game. `SLOTS.md` lists the boards and who has them.
   - `from` and `until` are optional, both days count. A sponsor disappears by itself after `until`, also on phones that are offline.
   - A single board beats a whole circuit, and a circuit beats `all`. Sponsors with an equal claim share the boards and swap every day.
   - Separate sponsors with a comma, no comma after the last one.

3. Wait a minute and look at the Actions tab. Green means published. Red means nothing changed for players; open it to read what to fix.

To remove a sponsor, delete the entry.

## What may be on a board

Players of any age allowed by the store listing see the boards. No alcohol, tobacco, gambling, dating, weapons or adult content, and only logos the sponsor has the right to use.
