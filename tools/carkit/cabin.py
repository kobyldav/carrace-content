"""Everything the driver sees: shell, dashboard, seats, console, doors, pedals, belts, cage, steering wheel.

Positions are in car space with the ground at y = 0; the driver sits at x < 0.
"""
import numpy as np

from .field import box, common, cut, cylinder, ellipsoid, mesh, moved, outline, prism, rotation, smin, spline, union
from .body import limited
from .fittings import on_surface
from .part import both, mirrored, part, placed, split
from .solid import block, box_uv, extrude, flipped, lathe, outward, plate, sheet, shape_points, smooth_path, sweep, tube

SIDE, TOP, FRONT = (2, 1), (0, 2), (0, 1)


def turned(p):
    """Rings about z built by lathe: make them face the driver (+z)."""
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3]
    return flipped(p) if np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])[:, 2].sum() < 0 else p


def moulded(field, low, high, cell, material, uv=1.0, normal=.0015):
    """A soft solid from a field with tiled UVs."""
    v, f = mesh(field, low, high, cell)
    from .field import gradient
    return box_uv(part(v, f, material, normal=gradient(field, v, normal)), uv)


def shell(field, windows, z, floor, inset=.028, cell=.018, belt=.93, upper="HEADLINER", lower="DOOR_PANEL", low_y=None):
    """The inside of the bodywork: pillars, roof and doors. `windows` are (shape, axes, where)."""
    inner = lambda p: field(p) + inset
    room = lambda p: np.maximum(inner(p), np.maximum(z[0] - p[:, 2], p[:, 2] - z[1]))
    v, f = mesh(room, (0, floor if low_y is None else low_y, z[0] - .02), (1.05, 1.6, z[1] + .02), cell)
    from .field import gradient
    p = part(v, f, upper, normal=gradient(inner, v, .004))
    # Only the skin: the cut ends and the bottom stay open.
    mid = p["vertices"][p["faces"]].mean(1)
    p = {**p, "faces": p["faces"][(mid[:, 2] > z[0] + .004) & (mid[:, 2] < z[1] - .004) & (mid[:, 1] > floor)]}
    for shape, axes, where in windows:
        v = p["vertices"]
        # Measured on the outer skin, so that the opening lies right behind the glass.
        q = v[:, :3] + v[:, 3:6] * inset
        p = split(p, limited(shape(q[:, axes[0]], q[:, axes[1]]), where(q, v[:, 3:6])))[1]
    low, high = split(p, p["vertices"][:, 1] - belt)
    low["material"] = low["label"] = lower
    return [box_uv(flipped(q)) for q in (low, high) if len(q["faces"])]


def dash(field, profile, width, cowls=(), cuts=(), material="DASH", inset=.03, cell=.008, soft=.02):
    """Dashboard from its side view (z, y), cowls (fields added) and cuts (fields removed), trimmed to the car."""
    body = prism(outline(profile, r=.012), SIDE, -width, width, .01)
    if cowls:
        body = union(body, *cowls, k=soft)
    if cuts:
        body = cut(body, *cuts, k=.004)
    solid = lambda p: np.maximum(body(p), field(p) + inset)
    profile = np.asarray(profile)
    return moulded(solid, (-width - .02, profile[:, 1].min() - .02, profile[:, 0].min() - .02), (width + .02, profile[:, 1].max() + .2, profile[:, 0].max() + .2), cell, material)


def cowl(at, half, height, near, far, thick=.012, power=2.6, drop=.03, narrow=.04, material="DASH"):
    """Hood over the dials: an arch at (x, y of its foot) from z = near back to z = far."""
    t = np.linspace(0, np.pi, 25)
    arch = np.column_stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / power), np.sin(t) ** (2 / power)])
    rows = []
    for z, grow, h in ((far, 0, height - drop), ((near + far) / 2, 0, height - drop * .35), (near + .010, 0, height), (near, -thick * .4, height), (near, -thick, height), (near - .012, -thick * 1.4, height), (far, -thick * 1.4, height - drop)):
        k = (near - z) / (near - far)
        rows.append(np.column_stack([at[0] + arch[:, 0] * (half + grow - narrow * k * .3), at[1] + arch[:, 1] * (h + grow), np.full(len(t), z) - .03 * (1 - arch[:, 1]) * (z > far)]))
    return outward_arch(sheet(np.array(rows), material, sharp=50), at)


def outward_arch(p, at):
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3]
    n, m = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c.mean(1)
    first = np.arange(len(f)) < len(f) // 3
    good = ((m - [at[0], at[1], 0])[first, :2] * n[first, :2]).sum() > 0
    return box_uv(p if good else flipped(p))


def sheet_facing(rows, material, facing, **more):
    """A surface whose front looks along `facing`."""
    p = sheet(np.asarray(rows, float), material, sharp=60, **more)
    v, f = p["vertices"], p["faces"]
    n = np.cross(v[f[:, 1], :3] - v[f[:, 0], :3], v[f[:, 2], :3] - v[f[:, 0], :3])
    return box_uv(p if (n @ np.asarray(facing, float)).sum() > 0 else flipped(p))


def vent(at, size, turn=None, bars=4, ring="TRIM_GLOSS", upright=1):
    """Air outlet with a frame and vanes, facing +z."""
    w, h = size
    outer = shape_points("box", w, h, r=min(w, h) * .3)
    inner = shape_points("box", w - .010, h - .010, r=min(w, h) * .25)
    out = [extrude(outer, .012, ring, .002, holes=[inner])]
    out.append(plate((0, 0, -.011), w - .008, h - .008, (0, 0, 1), "BLACK"))
    for y in np.linspace(-h / 2, h / 2, bars + 2)[1:-1]:
        out.append(block((w - .010, .0022, .012), "SWITCH", .0005, 1, (0, y, -.006), rotation(x=18)))
    for x in np.linspace(-w / 2, w / 2, upright + 2)[1:-1]:
        out.append(block((.003, h - .010, .006), "SWITCH", .0005, 1, (x, 0, -.003)))
    return [placed(p, at, turn) for p in out]


def round_vent(at, radius, turn=None, ring="CHROME"):
    out = [turned(lathe([(-.012, radius), (.002, radius), (.004, radius * .95), (0, radius * .87), (-.012, radius * .85)], ring, 28, axis=2)), turned(lathe([(-.012, radius * .86), (-.012, 0)], "BLACK", 20, axis=2))]
    for y in (-.45, 0, .45):
        out.append(block((radius * 1.6 * (1 - y * y) ** .5, .0025, .012), "SWITCH", .0005, 1, (0, y * radius, -.005), rotation(x=15)))
    out.append(turned(lathe([(-.003, radius * .22), (.004, radius * .2), (.004, 0)], ring, 14, axis=2)))
    return [placed(p, at, turn) for p in out]


def knob(at, radius, height, turn=None, material="KNOB", mark="LABEL_WHITE", grip=0):
    """Rotary control with a mark, facing +z."""
    steps = 24
    p = turned(lathe([(0, radius * 1.05), (height * .85, radius * .95), (height, radius * .85), (height, 0)], material, steps, axis=2, sharp=30))
    out = [p, block((radius * .14, radius * .7, .0012), mark, .0003, 1, (0, radius * .45, height))]
    if grip:
        out += [block((radius * .5, radius * 2.1, height * .5), material, .001, 1, (0, 0, height * 1.1))]
    return [placed(q, at, turn) for q in out]


def button(at, size, turn=None, material="SWITCH", cap=None, height=.005):
    """Key; round when size is one number."""
    if np.ndim(size) == 0:
        out = [turned(lathe([(0, size * 1.25), (height * .5, size * 1.25), (height * .5, size * 1.02)], "TRIM_GLOSS", 16, axis=2)), turned(lathe([(0, size), (height * .85, size), (height, size * .85), (height, 0)], cap or material, 16, axis=2))]
    else:
        out = [block((size[0], size[1], height * 2), cap or material, min(.0015, min(size) * .2), 1)]
    return [placed(p, at, turn) for p in out]


def toggle(at, turn=None, guard=False):
    out = [turned(lathe([(0, .008), (.003, .007), (.003, 0)], "CHROME", 6, axis=2, sharp=20)), tube([(0, 0, .002), (0, .006, .020)], [.0022, .0032], "CHROME", 8, smooth=False, caps=True)]
    if guard:
        out += [extrude([(-.009, -.013), (.009, -.013), (.009, .013), (-.009, .013)], .003, "SWITCH_RED", .001)] + [block((.0015, .024, .022), "SWITCH_RED", .0004, 1, (x, 0, .011)) for x in (-.010, .010)]
    return [placed(p, at, turn) for p in out]


def gauge(at, radius, face, turn=None, ring="TRIM_GLOSS", needle="NEEDLE", length=.86, hub=.13):
    """Round instrument; the face is a picture. Returns parts and the needle, which points up around its own pivot."""
    t = np.linspace(0, 2 * np.pi, 41)
    v = np.vstack([[0, 0, 0], np.column_stack([np.cos(t[:-1]) * radius, np.sin(t[:-1]) * radius, 0 * t[:-1]])])
    f = [[0, i + 1, (i + 1) % 40 + 1] for i in range(40)]
    dial = part(v, f, face, uv=np.column_stack([.5 + v[:, 0] / radius / 2, .5 - v[:, 1] / radius / 2]), normal=np.tile([0, 0, 1.], (len(v), 1)))
    bezel = turned(lathe([(-.004, radius * 1.09), (.012, radius * 1.08), (.014, radius * 1.04), (.012, radius * 1.01), (0, radius * .99)], ring, 40, axis=2))
    out = [placed(p, at, turn) for p in (dial, bezel)]
    if needle is None:
        return out, None
    hand = extrude([(-.0022, -radius * .16), (.0022, -radius * .16), (.0008, radius * length), (-.0008, radius * length)], .0012, needle)
    hand = placed(hand, (0, 0, .006))
    cap = turned(lathe([(.003, radius * hub), (.008, radius * hub * .95), (.0095, radius * hub * .75), (.0095, 0)], "TRIM_GLOSS", 20, axis=2))
    turn = np.eye(3) if turn is None else turn
    return out, {"parts": [hand, cap], "at": np.asarray(at, float), "turn": turn}


def steering_wheel(style, radius=.178, grip=.0155, rim="ALCANTARA_RIM", hub="TRIM", spokes="SPOKE", accent="STRIPE", lcd=None, badge=None, buttons=(), tilt_cover=True):
    """Steering wheel in its own frame: the driver looks along -z, y is up."""
    out, screen = [], None
    if style in ("round", "flat"):
        t = np.linspace(0, 2 * np.pi, 73)
        x, y = radius * np.sin(t), radius * np.cos(t)
        if style == "flat":
            low = -radius * .84
            y = np.where(y < low + .012, low + .012 * np.tanh((y - low) / .012 - 1) + 0, y)
        ring = np.column_stack([x, y, 0 * t])
        thick = grip * (1 + .10 * np.exp(-((np.abs(np.degrees(t) - 180) - 125) / 14) ** 2))
        a = np.stack([ring[:, 0], ring[:, 1], 0 * t], 1)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        u = np.linspace(0, 2 * np.pi, 13)
        rows = ring[:, None] + thick[:, None, None] * (np.cos(u)[None, :, None] * a[:, None] * .92 + np.sin(u)[None, :, None] * np.array([0, 0, 1.12]))
        uv = np.stack(np.meshgrid(t * radius, u * grip, indexing="ij"), -1)
        out.append(outward(sheet(rows, rim, uv, sharp=70)))
        # Mark at twelve o'clock.
        k = [70, 71, 72]
        band = np.concatenate([rows[[70, 71]], rows[[0, 1, 2]]])
        middle = np.concatenate([ring[[70, 71]], ring[[0, 1, 2]]])[:, None]
        out.append(outward(sheet(middle + (band - middle) * 1.09, accent, sharp=70)))
        for ang in (0, 180, 270):
            c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            if ang == 270:
                for sx in (-1, 1):
                    out.append(outward(sweep([(-.009, -.004), (.009, -.004), (.009, .004), (-.009, .004)], smooth_path([(sx * .030, -.045, -.010), (sx * .026, -.10, -.014), (sx * .022, -(radius * .84 if style == "flat" else radius) + .004, 0)], 4), spokes, up=(0, 0, 1))))
            else:
                # One satin arm that widens towards the boss, with a dark key panel on it.
                rows = []
                for x, y0, y1, z in ((.040, -.030, .024, -.004), (.075, -.024, .020, -.006), (.120, -.016, .014, -.007), (radius - .004, -.012, .011, 0)):
                    rows.append([(c * x, y0, z - .004), (c * x, y0, z), (c * x, y0 + .003, z + .003), (c * x, y1 - .003, z + .003), (c * x, y1, z), (c * x, y1, z - .004), (c * x, y0, z - .004)])
                out.append(outward(sheet(np.array(rows), spokes, sharp=30)))
                key = np.array([(c * .066, .014), (c * .122, .009), (c * .122, -.011), (c * .066, -.017)])
                out.append(extrude(key[::-1] if c > 0 else key, .006, "TRIM_GLOSS", .001))
        pad = shape_points("polygon", [(-.058, .046), (.058, .046), (.066, .010), (.050, -.050), (.020, -.066), (-.020, -.066), (-.050, -.050), (-.066, .010)], r=.018)
        out.append(placed(extrude(pad, .050, hub, .012, steps=4), (0, 0, .022)))
        top = .0225
    else:
        # Racing wheel: two grips on a plate with a display.
        plate_ring = shape_points("polygon", [(-.120, .070), (.120, .070), (.128, .030), (.115, -.055), (.060, -.078), (-.060, -.078), (-.115, -.055), (-.128, .030)], r=.016)
        out.append(placed(extrude(plate_ring, .022, "CARBON_FIBER", .004, steps=3), (0, 0, .012)))
        for s in (-1, 1):
            path = smooth_path([(s * .118, .072, 0), (s * .142, .066, .004), (s * .156, .038, .008), (s * .154, -.004, .008), (s * .150, -.045, .006), (s * .140, -.082, .004), (s * .112, -.086, 0), (s * .100, -.066, 0)], 5)
            size = grip * np.interp(np.linspace(0, 1, len(path)), [0, .1, .3, .5, .75, .92, 1], [.7, .9, 1.02, 1.2, 1.02, .8, .7])
            g = tube(path, size, rim, 12, smooth=False, caps=True)
            v = g["vertices"]
            v[:, 6:8] = v[:, [1, 0]]
            out.append(g)
        if lcd:
            w, h = lcd
            frame = shape_points("box", w + .014, h + .014, r=.004)
            out.append(placed(extrude(frame, .010, "TRIM_GLOSS", .002), (0, .024, .018)))
            screen = plate((0, .024, .0186), w, h, (0, 0, 1), "DISPLAY")
            for i in range(10):
                out.append(placed(block((.006, .0035, .003), "LED_OFF", .001, 1), ((i - 4.5) * .0095, .024 + h / 2 + .012, .013)))
        for at, kind, *more in buttons:
            at3 = (at[0], at[1], .012)
            out += knob(at3, .0095, .012, material=more[0] if more else "KNOB") if kind == "knob" else button(at3, .0065, cap=more[0] if more else "SWITCH")
        top = .012
    if badge:
        out.append(plate((0, badge[0], top + .0006), badge[1], badge[1], (0, 0, 1), "BADGE"))
    # Paddles, quick release and column.
    for s in (-1, 1):
        paddle = shape_points("polygon", [(.055, .040), (.118, .052), (.122, .018), (.112, -.028), (.060, -.012)], r=.006)
        p = placed(extrude(paddle if s > 0 else paddle[::-1] * [-1, 1], .003, "CARBON_FIBER" if style == "gt3" else spokes, .001), (0, 0, -.026))
        out.append(p)
    boss = lathe([(-.075, .030), (-.030, .030), (-.028, .042), (-.012, .042)], "CHROME" if style == "gt3" else "TRIM", 24, axis=2)
    v, f = boss["vertices"], boss["faces"]
    c = v[f][:, :, :3]
    n, m = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c.mean(1)
    out.append(flipped(boss) if (n[:, :2] * m[:, :2]).sum() < 0 else boss)
    return out, screen


def column(at, tilt, length=.30, stalks=True, material="TRIM"):
    """Column shroud and stalks behind a steering wheel; does not turn."""
    turn = rotation(x=-tilt)
    out = [placed(block((.10, .085, length), material, .022, 3, (0, -.012, -.075 - length / 2)), at, turn)]
    if stalks:
        for s, y in ((-1, .012), (1, .012), (-1, -.022)):
            out.append(placed(tube([(s * .045, y, -.085), (s * .10, y + .004, -.080), (s * .150, y + .012, -.066)], [.0055] * 9 + [.0062] * 8, "SWITCH", 8, bend=8, caps=True), at, turn))
    return out


def seat(at, recline=22, shell_material="CARBON_FIBER", middle="ALCANTARA", edge="LEATHER", width=.245, bolster=.105, racing=True, head=True, inserts="STITCH"):
    """Bucket seat. `at` is the hip point's place on the cushion (x, y, z)."""
    r = np.radians(recline)
    # Spine in side view: front of the cushion, hips, up the back to the head.
    spine = [(-.335, .075), (-.25, .070), (-.12, .025), (-.02, -.005), (.06, .025)]
    up = np.array([np.sin(r), np.cos(r)])
    base = np.array([.085, .055])
    spine += [tuple(base + up * d + np.array([np.cos(r), -np.sin(r)]) * bow) for d, bow in ((.06, .004), (.18, -.012), (.30, -.004), (.42, .008), (.54, .014), (.64, .010), (.74, .000), (.82, -.006))]
    s = np.linspace(0, 1, len(spine))
    path = smooth_path(np.array([(0, y, z) for z, y in spine]), 3)
    q = np.linspace(0, 1, len(path))
    half = np.interp(q, [0, .15, .35, .5, .62, .72, .82, .90, 1], [.215, .225, .215, .200, .225, .245, .175, .135, .115]) * width / .245
    side = np.interp(q, [0, .12, .3, .42, .6, .72, .80, .90, 1], [.045, .085, .13, .14, .13, .10, .05, .055, .03]) * bolster / .105
    way = np.gradient(path, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    front = np.cross(way, [1, 0, 0])                                # out of the padding, towards the driver
    if front[len(front) // 6, 1] < 0:
        front = -front
    parts = []
    u = np.array([0, .30, .58, .70, .80, .90, .97, 1.0])
    lift = np.array([0, .01, .06, .22, .55, .88, 1.0, .93])

    def surface(du, material, us, deep=0.0):
        rows = []
        for i in range(len(path)):
            row = []
            for t in du:
                h = np.interp(abs(t), u, lift) * side[i] - deep
                row.append(path[i] + np.array([1, 0, 0]) * t * half[i] + front[i] * h)
            rows.append(row)
        rows = np.array(rows)
        p = sheet(rows, material, sharp=70)
        v, f = p["vertices"], p["faces"]
        n = np.cross(v[f[:, 1], :3] - v[f[:, 0], :3], v[f[:, 2], :3] - v[f[:, 0], :3])
        return p if (n @ front[len(front) // 6]).sum() + (n @ front[-6]).sum() > 0 else flipped(p)

    parts.append(surface(np.linspace(-.62, .62, 9), middle, None))
    parts.append(surface([.62, .70, .78, .86, .93, .98, 1.0], edge, None))
    parts.append(surface([-1.0, -.98, -.93, -.86, -.78, -.70, -.62], edge, None))
    # Raised stripes across the middle.
    for k in range(5, len(path) - 4, 3):
        row = np.array([path[k] + np.array([1, 0, 0]) * t * half[k] + front[k] * (np.interp(abs(t), u, lift) * side[k] + .001) for t in np.linspace(-.6, .6, 7)])
        parts.append(sweep([(-.0025, -.002), (.0025, -.002), (0, .003)], row, inserts, up=front[k]))
    # Hard shell behind, with a rolled rim.
    rows = []
    for i in range(len(path)):
        row = []
        for t in np.linspace(-1, 1, 13):
            h = np.interp(abs(t), u, lift) * side[i]
            back = .050 * (1 - abs(t) ** 4)
            row.append(path[i] + np.array([1, 0, 0]) * t * (half[i] + .010) + front[i] * (h * abs(t) ** 2 * 1.0 - back))
        rows.append(row)
    back = sheet(np.array(rows), shell_material, sharp=70)
    v, f = back["vertices"], back["faces"]
    n = np.cross(v[f[:, 1], :3] - v[f[:, 0], :3], v[f[:, 2], :3] - v[f[:, 0], :3])
    parts.append(back if (n @ front[-6]).sum() < 0 else flipped(back))
    for sgn in (-1, 1):
        lip = np.array([path[i] + np.array([1, 0, 0]) * sgn * (half[i] + .004) + front[i] * side[i] * .93 for i in range(len(path))])
        parts.append(tube(lip, .0075, shell_material if racing else edge, 6, smooth=False))
    if racing:
        # Openings for the shoulder belts.
        k = int(len(path) * .80)
        for sgn in (-1, 1):
            c = path[k] + np.array([sgn * .062, 0, 0]) + front[k] * .010
            frame = np.stack([[1, 0, 0], np.cross(front[k], [1, 0, 0]), front[k]], 1)
            parts.append(placed(extrude(shape_points("box", .078, .034, r=.012), .008, "TRIM_GLOSS", .002, holes=[shape_points("box", .062, .020, r=.008)]), c, frame))
            parts.append(placed(plate((0, 0, -.002), .064, .022, (0, 0, 1), "BLACK"), c, frame))
    else:
        for sgn in (-1, 1):
            c = path[int(len(path) * .84)]
            parts.append(tube([c + [sgn * .05, -.03, 0], c + [sgn * .05, .05, .02]], .006, "CHROME", 8, smooth=False))
    parts.append(block((.30, .030, .42), "TRIM", .008, 1, (-0, -.085, -.10)))
    for sgn in (-1, 1):
        parts.append(block((.030, .035, .50), "STEEL", .004, 1, (sgn * .17, -.118, -.08)))
    return [box_uv(placed(p, at)) if p["material"] in (shell_material, middle, edge) else placed(p, at) for p in parts], {"path": path + np.asarray(at), "front": front, "half": half, "side": side}


def harness(at, frame, anchor, material="BELT", buckle="STEEL"):
    """Six-point belts lying on an empty seat; anchor is (y, z) of the shoulder mounts behind it."""
    path, front = frame["path"], frame["front"]
    n = len(path)
    x0 = at[0]
    out = []
    flat = [(-.0235, -.0012), (.0235, -.0012), (.0235, .0012), (-.0235, .0012)]
    lock = path[int(n * .36)] + front[int(n * .36)] * .040
    for s in (-1, 1):
        ks = np.linspace(.79, .42, 6)
        pts = [np.array([x0 + s * .075, anchor[0], anchor[1]])] + [path[int(n * .80)] + [s * .062, 0, 0] - front[int(n * .80)] * .01]
        pts += [path[int(n * k)] + np.array([s * np.interp(k, [.36, .55, .8], [.022, .055, .062]), 0, 0]) + front[int(n * k)] * np.interp(k, [.36, .55, .8], [.036, .020, .012]) for k in ks] + [lock + [s * .018, .012, 0]]
        way = smooth_path(pts, 4)
        ups = np.array([front[int(n * .6)]] * len(way))
        out.append(sweep(flat, way, material, up=ups))
        j = len(way) * 5 // 8
        out.append(placed(block((.058, .030, .008), buckle, .002, 1), way[j] + front[int(n * .6)] * .003, _frame(way[j + 1] - way[j - 1], front[int(n * .6)])))
        lap = smooth_path([lock + [s * .018, -.006, 0], path[int(n * .36)] + [s * .10, .02, -.005] + front[int(n * .36)] * .05, path[int(n * .38)] + [s * .205, .035, .02], path[int(n * .40)] + [s * .225, -.08, .06]], 4)
        out.append(sweep(flat, lap, material, up=(0, .8, -.6)))
        leg = smooth_path([lock + [s * .010, -.02, -.004], path[int(n * .26)] + [s * .03, .010, 0], path[int(n * .16)] + [s * .035, .006, 0]], 4)
        out.append(sweep([(a * .8, b) for a, b in flat], leg, material, up=(0, 1, 0)))
    normal = front[int(n * .36)] * .6 + front[int(n * .5)] * .4
    out += [placed(p, lock + normal * .004, _frame([0, 1, -.4], normal)) for p in (turned(lathe([(-.006, .030), (.008, .030), (.011, .026), (.011, 0)], buckle, 24, axis=2)), turned(lathe([(.011, .017), (.015, .015), (.015, 0)], "SWITCH_RED", 20, axis=2)), block((.050, .008, .004), buckle, .001, 1, (0, 0, .014)))]
    return out


def _frame(up, normal):
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    r = np.cross(up, n)
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(n, r), n], 1)


def belt3(at, frame, side, shoulder, material="BELT"):
    """Ordinary belt hanging from the pillar at rest, with its buckle by the tunnel."""
    out = [sweep([(-.023, -.001), (.023, -.001), (.023, .001), (-.023, .001)], smooth_path([shoulder, np.asarray(shoulder) + [side * .004, -.30, .02], np.asarray(shoulder) + [side * .01, -.62, .03]], 4), material, up=(side, 0, .4))]
    out.append(block((.012, .07, .035), "TRIM", .004, 2, shoulder))
    out.append(block((.022, .075, .04), "TRIM", .005, 2, (at[0] - side * .255, at[1] + .05, at[2] + .05), rotation(x=-20)))
    out.append(block((.012, .012, .030), "SWITCH_RED", .002, 1, (at[0] - side * .255, at[1] + .091, at[2] + .035), rotation(x=-20)))
    return out


def pedals(x, y, z, manual=False, wide=.07, floor_hung=True):
    """Pedals at (x, y, z) = middle of the brake."""
    out = []
    plan = [(0, wide, .062, 0), (.105, .050, .12, -.020)] + ([(-.095, .060, .062, 0)] if manual else [])
    for dx, w, h, dy in plan:
        turn = rotation(x=-28)
        out.append(placed(extrude(shape_points("box", w, h, r=.008), .006, "PEDAL", .0015), (x + dx, y + dy, z), turn))
        for k in np.linspace(-h / 2 + .010, h / 2 - .010, 4 if h < .1 else 7):
            out.append(placed(block((w * .8, .004, .003), "RUBBER", .001, 1, (0, k, .001)), (x + dx, y + dy, z), turn))
        out.append(tube([(x + dx, y + dy + .01, z - .006), (x + dx, y + dy + .10, z - .03), (x + dx, y + .28, z - .05)], .008, "STEEL", 8))
    out.append(placed(extrude(shape_points("box", .075, .22, r=.01), .006, "PEDAL", .0015), (x - (.20 if manual else .16), y - .02, z + .01), rotation(x=-35)))
    return out


def floor(field, z, y, x=.80, tunnel=(.10, .30), material="CARPET", fire=None):
    """Floor with the centre tunnel, the front wall and the rear wall."""
    half, top = tunnel
    line = [(-x, y + .10), (-x + .03, y), (-half - .05, y), (-half, y + .04), (-half + .015, top - .03), (-half + .05, top), (half - .05, top), (half - .015, top - .03), (half, y + .04), (half + .05, y), (x - .03, y), (x, y + .10)]
    zs = np.linspace(z[0], z[1], 7)
    p = sheet(np.array([[(a, b, q) for a, b in line] for q in zs]), material, sharp=60)
    out = [p if p["vertices"][:, 4].sum() > 0 else flipped(p)]
    foot = sheet(np.array([[(a, y, z[0] + .02), (a, y + .10, z[0] - .10), (a, y + .55, z[0] - .22)] for a in np.linspace(-x, x, 5)]), material, sharp=60)
    out.append(foot if foot["vertices"][:, 4].sum() > 0 else flipped(foot))
    return [box_uv(q) for q in out]


def console(field_, low, high, material, cell=.008):
    return moulded(field_, low, high, cell, material)


def shifter(at, style="selector", tilt=12):
    """Gear lever: `selector` for paddle cars, `ball` for a manual, `drum` for racing cars."""
    out = []
    if style == "ball":
        out.append(lathe_y([(0, .055), (.03, .040), (.055, .016)], "LEATHER", at))
        out.append(tube([np.array(at) + [0, .04, 0], np.array(at) + [0, .10, .004]], .006, "CHROME", 10, smooth=False))
        out.append(lathe_y([(.095, .010), (.100, .021), (.115, .026), (.130, .023), (.138, .012), (.139, 0)], "TRIM_GLOSS", at))
    elif style == "lever":
        out.append(lathe_y([(0, .050), (.03, .034), (.05, .016)], "LEATHER", at))
        out.append(placed(block((.044, .105, .050), "LEATHER", .018, 4, (0, .092, 0)), at, rotation(x=-tilt)))
        out.append(placed(block((.030, .006, .034), "CHROME", .002, 2, (0, .146, 0)), at, rotation(x=-tilt)))
    else:
        out.append(placed(block((.030, .040, .052), "TRIM_GLOSS", .009, 3, (0, .022, 0)), at, rotation(x=-tilt)))
        out.append(placed(block((.022, .006, .040), "CHROME", .002, 2, (0, .044, 0)), at, rotation(x=-tilt)))
    return out


def pillar(field, points, width=.050, inset=.026, material="HEADLINER", side=1):
    """Trim along a windscreen pillar. Points lie near the skin; both sides are made."""
    from .field import gradient
    q = smooth_path(np.asarray(points, float), 5)
    n = gradient(field, q, .01)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    from .field import evaluate
    q = q - n * (evaluate(field, q)[:, None] + inset)
    w = width / 2
    p = box_uv(sweep([(-w, .014), (-w * .75, -.010), (0, -.016), (w * .75, -.010), (w, .014)], q, material, up=n, sharp=60))
    return both([p])


def lathe_y(profile, material, at, steps=24):
    p = lathe(profile, material, steps, axis=1)
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3]
    n, m = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c.mean(1)
    good = (n[:, [0, 2]] * m[:, [0, 2]]).sum() + n[:, 1].sum() * .1 > 0
    return placed(p if good else flipped(p), at)


def cage(lines, radius=.019, material="CAGE"):
    """Tubes with small flanges at their ends."""
    return [tube(line, radius, material, 10, bend=6) for line in lines]


def centre_mirror(at, size=(.24, .062), turn=(0, 0), stalk=(0, .05, -.06)):
    w, h = size
    t = rotation(x=turn[0], y=turn[1])
    body = placed(block((w, h, .032), "TRIM", .014, 3, (0, 0, -.017)), at, t)
    glass = placed(extrude(shape_points("box", w * .94, h * .84, r=h * .3), .0004, "MIRROR_GLASS", back=False), np.asarray(at) + t @ np.array([0, 0, .0004]), t)
    arm = tube([np.asarray(at) + [0, 0, -.02], np.asarray(at) + np.asarray(stalk)], .007, "TRIM", 8, smooth=False)
    return [body, arm], glass


def extinguisher(at, turn=None, length=.34, radius=.055):
    out = [lathe([(-length / 2, 0), (-length / 2, radius * .8), (-length / 2 + .02, radius), (length / 2 - .05, radius), (length / 2 - .015, radius * .55), (length / 2, radius * .3), (length / 2 + .02, radius * .3), (length / 2 + .02, 0)], "SWITCH_RED", 24, axis=0)]
    v, f = out[0]["vertices"], out[0]["faces"]
    c = v[f][:, :, :3]
    n, m = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c.mean(1)
    if (n[:, 1:] * m[:, 1:]).sum() < 0:
        out[0] = flipped(out[0])
    for x in (-.09, .07):
        out.append(tube([(x, radius * 1.04 * np.cos(t), radius * 1.04 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 17)], .004, "STEEL", 6, smooth=False))
    return [placed(p, at, turn) for p in out]


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("np",)]
