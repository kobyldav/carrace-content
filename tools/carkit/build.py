"""Common ground of the cars: the body from tables, the usual cuts, wheels and aero parts."""
import numpy as np

from .body import FRONT, SIDE, TOP, Skin, from_above, from_front, glazing_front, glazing_side, onto, outline, right_side
from .field import Loft, arch, crest, cut, cylinder, dressed, face, mirror, smax, smin, spline, tubes, view
from .fittings import axes_of, block, floor_plate, lamp_bowl, on_surface, side_plate, smooth_path, sweep, wing
from .part import placed
from .solid import flipped, lathe, outward, rotation, sheet


def smooth_step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def lower_body(rows, crown=2.0, edge=0.0, ground=.10):
    """Lower half from stations.

    Row: z, bottom y, bottom half width, sill (x, y), waist (x, y), flank (x, y), shoulder (x, y), middle y.
    """
    rows = np.asarray(rows, float)
    z, yb, xb, xs, ys, xw, yw, xf, yf, xh, yh, yc = rows.T
    line = lambda x, y: list(zip(z, np.broadcast_to(x, z.shape), y))
    over = lambda t: line(xh * t, yh + (yc - yh) * (1 - t ** crown))
    lines = [line(0, yb), line(xb, yb), line(xs, ys), line(xw, yw), line(xf, yf), line(xh, yh), over(.86), over(.62), over(.32), line(0, yc)]
    return Loft(lines, tight=[0, .5, .4, 0, 0, edge, 0, 0, 0, 0])


def lines_body(z, *lines, tight=None, fair=.06):
    """A body from its long lines, bottom middle to top middle: every line is (x at each z, y at each z)."""
    even = lambda q: np.broadcast_to(np.asarray(q, float), len(z))
    return Loft([list(zip(z, even(x), even(y))) for x, y in lines], tight=tight or [0, .5, .5] + [0] * (len(lines) - 3), fair=fair)


def hollow(outline_of, axes, depth, ramp=None, edge=.05, low=.6):
    """A scoop pressed into a panel: full `depth` well inside the outline; `ramp(p)` 0..1 lets it deepen."""
    def f(p):
        d = depth * smooth_step(-outline_of(p[:, axes[0]], p[:, axes[1]]) / edge) * np.clip((np.abs(p[:, 0]) - low) / .1, 0, 1)
        return -d if ramp is None else -d * ramp(p)
    return f


def cabin_body(rows, base=.5, front=(.15, .6, .42), rear=(.5, .8, .22), rail=.25, crown=2.4, bulge=.018, fair=.045):
    """Glasshouse. Row: z, roof y in the middle, rail half width, drop of the rail, belt half width, belt y.

    front and rear: (from z, over this length, curvature in plan).
    """
    rows = np.asarray(rows, float)
    z, yr, xr, dr, xb, yb = rows.T
    line = lambda x, y: list(zip(z, np.broadcast_to(x, z.shape), y))
    over = lambda t: line(xr * t, yr - dr * t ** crown)
    middle = line((xb + xr) / 2 + bulge, (yb + yr - dr) / 2 + bulge * .6)
    lines = [line(0, z * 0 + base), line(xb + .01, z * 0 + base), line(xb, yb), middle, line(xr, yr - dr), over(.80), over(.5), over(.25), line(0, yr)]

    def bend(p):
        x, zz = np.abs(p[:, 0]), p[:, 2]
        return zz - smooth_step((front[0] - zz) / front[1]) * front[2] * x ** 2 + smooth_step((zz - rear[0]) / rear[1]) * rear[2] * x ** 2

    return Loft(lines, tight=[0, 0, 0, 0, rail, 0, 0, 0, 0], bend=bend, fair=fair)


def nose_face(points, curve, power=2.6, wide=.92, slope=.35):
    """Front of the car: z against height, pulled back towards the sides."""
    zf = spline(points)
    return face(lambda x, y: zf(y) + curve * np.clip(np.abs(x) / wide, 0, 1.2) ** power, -1, slope)


def tail_face(points, curve, power=2.6, wide=.92, slope=.3):
    zr = spline(points)
    return face(lambda x, y: zr(y) - curve * np.clip(np.abs(x) / wide, 0, 1.2) ** power, 1, slope)


def whole_body(lower, swells, front, rear, cabin, wheels, lips=(.014, .014), lip_radius=.06, shoulder=.70, nose_k=.10, tail_k=.05, cabin_k=.05, arch_k=.010, extra=None, before=None, arch_half=(.42, .44), marks=()):
    """Join the pieces. swells: (field, softness); wheels: ((z, y, opening radius, x middle), ...)."""
    def body(p):
        d = lower(p)
        for field, k in swells:
            d = smin(d, field(p), k)
        if before is not None:
            d = before(p, d)
        if front is not None:
            d = smax(d, front(p), nose_k)
        if rear is not None:
            d = smax(d, rear(p), tail_k)
        if cabin is not None:
            d = smin(d, cabin(p), cabin_k)
        if extra is not None:
            d = extra(p, d)
        for (z, y, r, _), h in zip(wheels, lips):
            q = np.hypot(p[:, 2] - z, p[:, 1] - y)
            d = d - h * np.exp(-((q - r - .022) / .032) ** 2) * np.clip((p[:, 0] - shoulder) / .12, 0, 1) * np.clip((y + r + .12 - p[:, 1]) / .1, 0, 1)
        for m in marks:
            d = d - m(p)
        return d

    arches = [cylinder((x, y, z), r, half) for (z, y, r, x), half in zip(wheels, arch_half)]
    return mirror(cut(body, *arches, k=arch_k))


class Cuts(Skin):
    """The usual openings of a car, one line each."""

    def houses(self, wheels, inner=0.0):
        for i, (z, y, r, _) in enumerate(wheels):
            v = self.parts["paint"]["vertices"]
            self.take_value("house%d" % i, "paint", np.hypot(v[:, 2] - z, v[:, 1] - y) - r - .006 if not inner else np.maximum(np.hypot(v[:, 2] - z, v[:, 1] - y) - r - .006, inner - np.abs(v[:, 0])), None, "LINER")

    def windscreen(self, shape, low=.85, back=.15, band=.026, steep=-.2, behind=None):
        """behind(x): the glass starts only behind this line across the car."""
        where = glazing_front(back, low, steep)
        limit = where if behind is None else lambda v, n: np.maximum(where(v, n), behind(v[:, 0]) - v[:, 2])
        self.take("frit", "paint", shape, FRONT, limit, "TRIM_GLOSS")
        self.take("screen", "frit", shape, FRONT, None, "GLASS_FRONT", grow=-band)

    def side_window(self, shape, pillars=(), band=.014, name="side", where=None):
        self.take(name, "paint", shape, SIDE, where or glazing_side(), "TRIM_GLOSS")

        def glass(a, b):
            d = shape(a, b)
            for q in pillars:
                d = np.maximum(d, -q(a, b))
            return d
        self.take(name + "_glass", name, glass, SIDE, None, "GLASS_SIDE", grow=-band)

    def rear_window(self, shape, axes=TOP, where=None, band=.02, name="back"):
        self.take(name, "paint", shape, axes, where or from_above(.7, .2), "TRIM_GLOSS")
        self.take(name + "_glass", name, shape, axes, None, "GLASS_REAR", grow=-band)

    def inlet(self, name, shape, axes, where, depth=.05, material="MESH", wall="TRIM_GLOSS", source="paint", lip=None, lip_material="TRIM"):
        if lip:
            self.take(name + "_lip", source, lambda a, b: shape(a, b) - lip, axes, where, lip_material)
            source = name + "_lip"
        self.take(name, source, shape, axes, where, material)
        self.sink(name, depth, material, wall)

    def patch(self, name, shape, axes, where, material, source="paint"):
        self.take(name, source, shape, axes, where, material)

    def lamp(self, centre, way, shape, reach=.30, ring=.008, steep=.1, source="paint", name="lamp", glass="LENS", rim="TRIM_GLOSS"):
        way = np.asarray(way, float) / np.linalg.norm(way)
        near = lambda v, n: (np.linalg.norm(v - np.array(centre), axis=1) < reach) & (n @ way > steep)
        self.take_value(name + "_ring", source, view(centre, way, shape)(self.parts[source]["vertices"]), near, rim)
        self.take_value(name + "_glass", name + "_ring", view(centre, way, shape)(self.parts[name + "_ring"]["vertices"]) + ring, None, glass)

    def lines(self, rows, source="paint"):
        """Panel joints: (outline or line, axes, where[, width])."""
        for shape, axes, where, *width in rows:
            self.gap(source, shape, axes, width[0] if width else .0045, where=where)


def lamp_inside(field, centre, way, points, levels=((1.0, .003), (.94, .022), (.80, .050), (0, .055)), material="LAMP_DARK"):
    """Bowl behind a lamp of any outline (points in the lamp plane, counter-clockwise)."""
    points = np.asarray(points, float)
    # Even steps round the outline.
    ring = np.vstack([points, points[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    t = np.linspace(0, s[-1], 45)[:-1]
    even = np.column_stack([np.interp(t, s, ring[:, k]) for k in (0, 1)])
    middle = even.mean(0)
    a, b, _ = axes_of(way)
    return lamp_bowl(field, np.asarray(centre) + middle[0] * a + middle[1] * b, way, even - middle, levels, material)


def light_strip(field, centre, way, points, material="LIGHT_WHITE", size=.006, deep=.012):
    """A lit line inside a lamp, drawn in the lamp plane."""
    a, b, way = axes_of(way)
    q = np.asarray(centre) + np.asarray(points, float)[:, :1] * a + np.asarray(points, float)[:, 1:] * b
    q = on_surface(field, q, -way) - way * deep
    return sweep([(-size, -size * .5), (size, -size * .5), (size, size * .5), (-size, size * .5)], smooth_path(q, 4), material, up=way)


def lamp_blocks(field, centre, way, spots, size=(.036, .030), lens="LIGHT_WHITE", deep=.030, r=.008, turn=0):
    """Square or round projectors in chrome frames."""
    a, b, way = axes_of(way)
    frame = np.stack([a, b, way], 1) @ rotation(z=turn)
    out = []
    for x, y in spots:
        c = on_surface(field, [np.asarray(centre) + x * a + y * b], -way)[0] - way * deep
        out.append(placed(block((size[0], size[1], .012), lens, r, 2), c, frame))
        out.append(placed(block((size[0] + .014, size[1] + .014, .010), "CHROME", r + .004, 2), c - way * .006, frame))
    return out


def splitter(edge, y, thick, back, material="CARBON_FIBER", bevel=.004):
    """Front blade: the edge is (x, z) for x from 0 outwards."""
    edge = smooth_path(np.column_stack([np.asarray(edge, float), np.zeros(len(edge))]), 6)[:, :2]
    ring = np.vstack([edge[::-1] * [-1, 1], edge[1:], [(edge[-1, 0], back), (-edge[-1, 0], back)]])
    return floor_plate(ring, y, thick, material, bevel)


def two_part_wing(span, y, z, chord, flap, angle=6, flap_angle=24, sag=0.0, sweep_back=0.0, twist=0.0, material="CARBON_FIBER", n=15):
    main = [(x, y - sag * (abs(x) / span) ** 2, z + sweep_back * (x / span) ** 2, chord, angle + twist * (1 - (x / span) ** 2)) for x in np.linspace(-span, span, n)]
    out = [wing(main, material, .10, .07)]
    if flap:
        rise = chord * np.sin(np.radians(angle)) + .014
        out.append(wing([(x, yy + rise + .022, zz + chord * .93, flap, a + flap_angle) for x, yy, zz, c, a in main], material, .10, .06))
    return out


def ring_facing(profile, material, group, sign=-1):
    """A turned part about the wheel axis that faces outwards (-x)."""
    p = lathe(profile, material, 28, group=group)
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3]
    return flipped(p) if np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])[:, 0].sum() * sign < 0 else p


def star(style, rim, face_x, dish, group, material="RIM", second="RIM_SECOND"):
    """Spokes by design name."""
    from .wheel import around, spoke
    q, f, d = rim, face_x, dish
    out = []
    if style == "race10":            # ten slim double-bent spokes
        out += around(spoke([(.045, .020, f + d, f + d + .05, .004, 0), (.085, .014, f + d - .006, f + d + .04, .004, 0), (q * .72, .011, f + d * .55, f + d * .55 + .036, .004, 0), (q - .006, .016, f + .002, f + .036, .004, 0)], group, material), 10)
    elif style == "fork10":          # ten forged Y spokes with open ends
        out += around(spoke([(.045, .015, f + d, f + d + .05, .004, 0), (.085, .011, f + d - .006, f + d + .040, .004, 0), (q * .60, .010, f + d * .62, f + d * .62 + .036, .004, 0)], group, material), 10)
        for s in (-1, 1):
            out += around(spoke([(q * .57, .007, f + d * .64, f + d * .64 + .034, .003, s * .003), (q * .78, .0065, f + d * .30, f + d * .30 + .032, .003, s * .017), (q - .005, .008, f + .001, f + .034, .003, s * .034)], group, material), 10)
    elif style == "race5twin":       # five pairs
        for s in (-1, 1):
            out += around(spoke([(.045, .015, f + d, f + d + .05, .004, s * .016), (q * .55, .012, f + d * .7, f + d * .7 + .038, .004, s * .022), (q - .006, .014, f + .002, f + .036, .004, s * .040)], group, material), 6)
    elif style == "five":            # five broad spokes with a groove
        out += around(spoke([(.050, .040, f + d, f + d + .05, .008, 0), (.110, .032, f + d - .012, f + d + .035, .008, 0), (q * .75, .030, f + d * .35, f + d * .35 + .035, .008, 0), (q - .005, .042, f, f + .036, .008, 0)], group, material), 5)
        out += around(spoke([(.085, .006, f + d - .009, f + d + .01, .002, 0), (q - .03, .009, f + d * .1 - .003, f + d * .1 + .01, .002, 0)], group, second), 5)
    elif style == "holes5":          # a dished plate with five round windows
        from .wheel import bolts
        from .solid import extrude, shape_points
        ring = lambda r, n: np.array([(r * np.cos(t), r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)])
        holes = [ring(q * .215, 18) + q * .60 * np.array([np.cos(a), np.sin(a)]) for a in np.radians(90 + 72 * np.arange(5))]
        p = extrude(ring(q * .90, 60), .022, material, .003, holes=holes)
        v = p["vertices"]
        v[:, :3], v[:, 3:6] = np.column_stack([f + d - v[:, 2], v[:, 1], v[:, 0]]), np.column_stack([-v[:, 5], v[:, 4], v[:, 3]])
        p["group"] = group
        out.append(p)
        out.append(ring_facing([(f + d + .002, q * .895), (f + d * .5, q * .93), (f + .004, q - .006)], material, group))
    elif style == "twin5":           # five spokes, each split by a slot, cast in one piece
        out += around(spoke([(.045, .036, f + d, f + d + .05, .008, 0), (.098, .032, f + d - .010, f + d + .035, .008, 0)], group, material), 5)
        for s in (-1, 1):
            out += around(spoke([(.092, .013, f + d - .010, f + d + .035, .005, s * .018), (q * .75, .013, f + d * .35, f + d * .35 + .035, .005, s * .022), (q - .005, .018, f, f + .036, .006, s * .034)], group, material), 5)
    elif style in ("six", "seven"):   # forged spokes with a waist
        out += around(spoke([(.048, .030, f + d, f + d + .05, .007, 0), (.105, .023, f + d - .010, f + d + .035, .007, 0), (q * .72, .020, f + d * .40, f + d * .40 + .036, .006, 0), (q - .005, .032, f, f + .036, .007, 0)], group, material), 6 if style == "six" else 7)
    elif style == "fork7":           # seven Y spokes
        out += around(spoke([(.045, .024, f + d, f + d + .05, .006, 0), (.120, .018, f + d - .012, f + d + .034, .006, 0)], group, material), 7)
        for s in (-1, 1):
            out += around(spoke([(.112, .013, f + d - .010, f + d + .034, .005, s * .008), (q - .005, .014, f, f + .034, .005, s * .060)], group, material), 7)
    elif style == "blade5":          # five twisted blades, two colours
        for k, (m, s) in enumerate(((material, 1), (second, -1))):
            out += around(spoke([(.050, .022, f + d + .002 * k, f + d + .05, .005, s * .020), (q * .6, .017, f + d * .5 + .004 * k, f + d * .5 + .036, .005, s * .040), (q - .005, .024, f + .003 * k, f + .036, .005, s * .062)], group, m), 5)
    elif style == "mesh":            # crossed net
        for s in (-1, 1):
            out += around(spoke([(.050, .010, f + d, f + d + .045, .003, 0), (q * .62, .008, f + d * .55, f + d * .55 + .03, .003, s * .036), (q - .005, .009, f + .001, f + .03, .003, s * .012)], group, material), 14)
    elif style == "eight":           # eight round fingers, deep dish
        out += around(spoke([(.040, .017, f + d, f + d + .05, .007, 0), (.080, .013, f + d - .012, f + d + .030, .008, 0), (q * .70, .0135, f + d * .42, f + d * .42 + .034, .008, 0), (q - .005, .020, f + .012, f + .044, .007, 0)], group, material), 8)
    elif style == "turbine":         # many short arms with dark pockets (city car)
        out += around(spoke([(.055, .030, f + d, f + d + .05, .006, 0), (.115, .022, f + d - .010, f + d + .035, .006, .006), (q - .005, .034, f, f + .034, .006, .030)], group, material), 5)
        out += around(spoke([(.060, .012, f + d + .004, f + d + .05, .003, .010), (q - .006, .012, f + .006, f + .034, .003, .072)], group, second), 5)
    elif style == "wedge5":          # five flat wedges in a bolted three-piece rim
        from .wheel import bolts
        out += around(spoke([(.045, .034, f + d, f + d + .05, .005, 0), (.088, .062, f + d, f + d + .045, .005, 0), (q * .60, .048, f + d, f + d + .040, .005, 0), (q * .82, .046, f + d, f + d + .036, .005, 0)], group, material), 5)
        out.append(ring_facing([(f + d + .040, q * .77), (f + d + .002, q * .775), (f + d - .001, q * .79), (f + d - .001, q * .92), (f + d - .012, q * .955), (f + d + .02, q - .004)], material, group))
        out += bolts(f + d + .012, q * .865, 30, group, "STEEL", .0042)
    elif style == "vanes18":         # many slim straight arms around a drilled centre
        from .wheel import bolts
        out += around(spoke([(q * .36, .0085, f + d * .9, f + d + .04, .003, 0), (q * .68, .0070, f + d * .62, f + d * .62 + .034, .003, 0), (q - .005, .0095, f + .002, f + .034, .003, 0)], group, material), 18)
        out.append(ring_facing([(f + d + .04, .050), (f + d, .056), (f + d - .003, q * .30), (f + d * .9, q * .39), (f + d * .9 + .03, q * .41)], material, group))
        out += bolts(f + d - .002, q * .345, 9, group, "BLACK", .008)
    elif style == "star10":          # ten straight spokes in pairs, road car
        for s in (-1, 1):
            out += around(spoke([(.050, .014, f + d, f + d + .05, .005, s * .016), (q * .55, .012, f + d * .55, f + d * .55 + .038, .005, s * .030), (q - .005, .015, f, f + .036, .005, s * .036)], group, material), 5)
    return out


def wheel_set(front, rear, style="race10", lock=True, bolts_n=5, caliper_angles=(160, 20), dishes=(.030, .060), hub="RIM", caliper_material="CALIPER"):
    """Both left wheels. front/rear: (radius, width, rim radius, z, half track, disc radius)."""
    from .wheel import barrel, bolts, caliper, centre_lock, disc, tyre
    out, still = {}, []
    for (r, w, q, z, t, brake), group, dish, angle in ((front, "LF", dishes[0], caliper_angles[0]), (rear, "LR", dishes[1], caliper_angles[1])):
        f = -w / 2 + .020
        parts = tyre(r, w, q, group) + barrel(q, w, group, "RIM")
        parts += star(style, q, f, dish, group)
        parts.append(ring_facing([(f + dish + .02, .066), (f + dish - .002, .062), (f + dish - .008, .052), (f + dish - .008, .030)], hub, group))
        if lock:
            parts += centre_lock(f + dish - .006, group)
        else:
            parts += bolts(f + dish + .000, .050, bolts_n, group, "STEEL", .0085)
            parts.append(ring_facing([(f + dish - .002, .033), (f + dish - .012, .031), (f + dish - .014, .026), (f + dish - .014, 0)], "TRIM_GLOSS", group))
        # Valve.
        parts += [placed(lathe([(0, .004), (-.022, .003), (-.022, 0)], "STEEL", 6, group=group), (f + .012, q - .024, .03))]
        parts += disc(brake, -.02, group)
        out[group] = (parts, np.array([-t, r, z]))
        still.append(placed(caliper(brake, -.02, angle, material=caliper_material), (-t, r, z)))
    return out, still


def tail_floor(z0, z1, y0, y1, half, fins, material="CARBON_FIBER"):
    """Diffuser with fins that stay above its mouth."""
    rows = [[(x, y0, z0), (x, y0 + (y1 - y0) * .12, z0 + (z1 - z0) * .4), (x, y0 + (y1 - y0) * .5, z0 + (z1 - z0) * .78), (x, y1, z1)] for x in np.linspace(-half, half, 9)]
    p = sheet(np.array(rows), material)
    whole = [p if p["vertices"][:, 4].sum() < 0 else flipped(p)]
    lo = lambda t: y0 + .010 + (y1 - y0) * .32 * t ** 2
    half_parts = [side_plate([(z0, y0 + .02), (z0, lo(0)), (z0 + (z1 - z0) * .5, lo(.5)), (z1 - .01, lo(1)), (z1, y1 - .01), (z0 + (z1 - z0) * .78, y0 + (y1 - y0) * .5), (z0 + (z1 - z0) * .4, y0 + (y1 - y0) * .13)], x, .006, material, .0015) for x in fins]
    return half_parts, whole


def pins(field, spots, material="STEEL"):
    """Quick-release pins on lids: (x, z) from above."""
    out = []
    for x, z in spots:
        q, _ = onto(field, [[x, 0, z]], -2, 1.5, 1.2)
        from .fittings import lathe as turn
        from .cabin import lathe_y
        out.append(lathe_y([(.001, .017), (.003, .016), (.003, .008), (.010, .007), (.011, 0)], material, q[0], 14))
    return out


def tow_hook(at, material="SWITCH_RED"):
    from .cabin import tube
    t = np.linspace(0, 2 * np.pi, 13)
    return tube([np.array(at) + [.022 * np.cos(a), .022 * np.sin(a), 0] for a in t], .005, material, 6, smooth=False)


def canard(field, points, material="CARBON_FIBER", rise=.035, thick=.004):
    """Dive plane. Points (z, y, how far it stands out) along the bumper side."""
    points = np.maximum(smooth_path(np.asarray(points, float), 4), [-9, 0, .004])
    q, _ = onto(field, [[0, y, z] for z, y, _ in points], -1, 1.2, 1.0)
    out = points[:, 2]
    rows = []
    for k in range(len(q)):
        i, o = q[k] - [.01, 0, 0], q[k] + [out[k], rise * out[k] / max(out.max(), 1e-6), 0]
        rows.append([i, o, o + [0, thick, 0], i + [0, thick, 0], i])
    return outward(sheet(np.array(rows), material, sharp=30))


def base_physics(**values):
    """Numbers shared by all cars; every car sets the ones that give it its character."""
    out = {"rest": .32, "droop": .11, "floor_offset": .4, "curb_mu": 1.05, "engine_friction_nm": 0, "engine_viscous": 0, "drs_enabled": False, "aero_model": "BODY", "aero_drag": 1.0}
    out.update(values)
    out.setdefault("coast_rpm", out["redline_rpm"])
    out.setdefault("radius", round((out["front_radius"] + out["rear_radius"]) / 2, 4))
    from .pack import set_cg
    height = out.pop("cg_height")
    front = out.pop("front_share")
    out["cg"] = [0, 0, round(out["rear_z"] - front * (out["rear_z"] - out["front_z"]), 4)]
    return set_cg(out, height)




def usual_places(d):
    """Thirty logo places in the usual spots of a car; positions along the surface matter, the depth is found by itself.

    d: front/rear axle z, and rows (y, z, width) or as named below. Missing rows are left out.
    """
    fz, rz = d["fz"], d["rz"]
    out = []

    def add(name, words, shape, centre, way, width, turn=0, both=True):
        out.append((name, words + (", both sides" if both else ""), shape, [(centre, way, width, turn)], *(["both"] if both else [])))

    y, z, w = d["screen"]
    add("windscreen", "sun strip across the top of the windscreen", "8:1", (0, y, z), (0, .55, -.85), w, 0, False)
    y, z, w = d["lid"]
    add("lid", "front lid, large field", "4:1", (0, y, z), (0, 1, -.15), w, 0, False)
    if "lid2" in d:
        y, z, w = d["lid2"]
        add("lid-top", "front lid, second field", "4:1", (0, y, z), (0, 1, -.15), w, 0, False)
    if "lid_side" in d:
        x, y, z, w = d["lid_side"]
        add("lid-side", "front lid, outer edge", "4:1", (x, y, z), (.1, 1, -.15), w)
    y, z, w = d["nose"]
    add("nose", "nose above the grille", "8:1", (0, y, z), d.get("nose_way", (0, .35, -.94)), w, 0, False)
    y, z, w = d["mouth"]
    add("mouth", "small plate in the grille", "4:1", (0, y, z), (0, 0, -1), w, 0, False)
    x, y, z, w = d["bumper"]
    add("bumper", "front bumper, outer corner", "4:1", (x, y, z), (.45, 0, -.9), w)
    x, y, z, w = d["arch"]
    add("wing-front", "front wing above the wheel", "4:1", (x, y, z), (.70, .70, 0), w)
    x, y, z, w = d["behind"]
    add("wing-back", "behind the front wheel", "4:1", (x, y, z), (1, .1, 0), w)
    if "behind2" in d:
        x, y, z, w = d["behind2"]
        add("wing-back-low", "behind the front wheel, second field", "4:1", (x, y, z), (1, 0, 0), w)
    y, z, w = d["number"]
    add("door-number", "door, start number field", "1:1", (1, y, z), (1, 0, 0), w)
    y, z, w = d["door"]
    add("door-large", "door, large field", "4:1", (1, y, z), (1, 0, 0), w)
    y, z, w = d["top"]
    add("door-top", "door, below the window", "8:1", (.95, y, z), (1, .3, 0), w)
    y, z, w = d["low"]
    add("door-low", "door, lower edge", "8:1", (1, y, z), (1, 0, 0), w)
    y, z, w = d["skirt"]
    add("skirt", "side skirt", "8:1", (1, y, z), (1, 0, 0), w)
    y, z, w, t = d["window"]
    add("window", "rear side window", "4:1", (.75, y, z), (1, .4, .05), w, t)
    y, z, w = d["roof"]
    add("roof", "roof", "4:1", (0, y, z), (0, 1, 0), w, 0, False)
    x, y, z, w = d["rail"]
    add("roof-edge", "above the side window", "8:1", (x, y, z), (.8, .7, 0), w)
    y, z, w = d["flank"]
    add("flank", "before the rear wheel", "1:1", (1, y, z), (1, 0, 0), w)
    if "flank2" in d:
        y, z, w = d["flank2"]
        add("flank-top", "rear wing before the wheel, upper field", "4:1", (1, y, z), (1, .3, 0), w)
    x, y, z, w = d["haunch"]
    add("haunch-top", "rear wing above the wheel", "4:1", (x, y, z), (.75, .65, 0), w)
    y, z, w = d["corner"]
    add("haunch-back", "rear wing behind the wheel", "4:1", (.95, y, z), (1, .1, .25), w)
    if "glass" in d:
        y, z, w = d["glass"]
        add("rear-window", "top edge of the rear window", "8:1", (0, y, z), d.get("glass_way", (0, .92, .38)), w, 0, False)
    y, z, w = d["deck"]
    add("deck", "rear deck", d.get("deck_shape", "8:1"), (0, y, z), (0, .97, .2), w, 0, False)
    y, z, w = d["tail"]
    add("tail", "tail, upper field", "8:1", (0, y, z), (0, .1, 1), w, 0, False)
    y, z, w = d["plate"]
    add("bumper-rear", "rear bumper, middle", d.get("plate_shape", "4:1"), (0, y, z), (0, 0, 1), w, 0, False)
    if "tail_side" in d:
        x, y, z, w = d["tail_side"]
        add("tail-side", "tail, outside", "4:1", (x, y, z), (.3, 0, .95), w)
    if "wing" in d:
        y, z, w = d["wing"]
        add("wing-main", "rear wing, upper side", "4:1", (0, y, z), (0, 1, -.1), w, 0, False)
    if "flap" in d:
        y, z, w = d["flap"]
        add("wing-flap", "rear wing, seen from behind", "8:1", (0, y, z), d.get("flap_way", (0, -.86, .5)), w, 0, False)
    if "endplate" in d:
        x, y, z, w = d["endplate"]
        add("endplate", "end plates of the rear wing", "4:1", (x, y, z), (1, 0, 0), w)
    x, y, z, w = d["mirror"]
    add("mirror", "door mirrors", "4:1", (x, y, z), (0, .1, -1), w)
    return out + d.get("more", [])


__all__ = [n for n in dir() if not n.startswith("_")]
