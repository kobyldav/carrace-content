# Sponsor boards and logos on cars

The game shows these pictures on boards beside its circuits and on its own cars, each of which has about 30 places for logos. Installed games read the list when their menu opens, so a change needs no new version. It can take a few minutes to arrive, and shows from the next race.

**Everything here is public**, also pictures of campaigns that have not started. Keep prices, contracts and contacts somewhere private.

## Add a sponsor

1. Upload the pictures to `pictures/` (Add file, Upload files). PNG, JPG or WebP:

   | Shape | Size | Boards |
   | --- | --- | --- |
   | `8:1` | 2048 x 256 | bridges over the track |
   | `4:1` | 1024 x 256 | boards beside the track |
   | `1:1` | 512 x 512 | towers |

   Cars use the same three shapes. For a car send a PNG with a transparent ground, so that the paint shows around the logo; boards put it on white.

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

   - `where`: `"all"` is every circuit, `"track-rowan-park"` one whole circuit, `"track-rowan-park/bridge_1"` a single board. `"singapore"` is the circuit inside the game.
   - For cars, `"cars"` is every place on every car, `"car-norden-rs"` one whole car, `"car-norden-rs/door-large"` a single place on it. `"all"` does not include cars. A place marked "both sides" is one place with the logo on the left and on the right.
   - [`SLOTS.md`](SLOTS.md) lists all boards and places, shows each car with numbered places and says who has them.
   - `from` and `until` are optional, both days count. A sponsor disappears by itself after `until`, also on phones that are offline.
   - A single board beats a whole circuit, and a circuit beats `all`; a single place beats a whole car, and a car beats `cars`. Sponsors with an equal claim share the boards and swap every day.
   - Separate sponsors with a comma, no comma after the last one.

3. Wait a minute and look at the Actions tab. Green means published. Red means nothing changed for players; open it to read what to fix.

To remove a sponsor, delete the entry.

## Thirty sponsors on one car

One entry for each sponsor, each with its own place:

```json
{
  "sponsors": [
    {"name": "Example Tyres", "where": ["car-norden-rs/windscreen"], "pictures": {"8:1": "tyres-8x1.png"}},
    {"name": "Example Oil", "where": ["car-norden-rs/door-large", "car-norden-rs/lid"], "pictures": {"4:1": "oil-4x1.png"}},
    {"name": "Example Bank", "where": ["car-norden-rs/door-number"], "pictures": {"1:1": "bank-1x1.png"}}
  ]
}
```

The picture has to have the shape of the place. Cars need a version of the game that knows logo places; older ones show bare paint.

## What may be on a board

Players of any age allowed by the store listing see the boards. No alcohol, tobacco, gambling, dating, weapons or adult content, and only logos the sponsor has the right to use.
