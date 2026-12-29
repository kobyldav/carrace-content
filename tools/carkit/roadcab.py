"""Cockpit of a road car: dashboard, dials or screens, console, seats, doors. Shapes, trim and controls come from each car."""
import numpy as np

from . import cabin as c
from .body import FRONT, SIDE, outline
from .field import common, prism, rotation
from .fittings import on_surface
from .part import placed
from .racecab import openings
from .solid import block, lathe, plate, smooth_path, sweep, tube


def tuck(field, parts, gap):
    """Moves whatever comes closer to the skin than `gap` inwards, so that nothing pokes out."""
    from .field import evaluate, gradient
    out = []
    for p in parts:
        v = p["vertices"].copy()
        for _ in range(4):
            over = np.maximum(evaluate(field, v[:, :3]) + gap, 0)
            v[:, :3] -= gradient(field, v[:, :3], .01) * over[:, None]
        out.append({**p, "vertices": v})
    return out


def build(car, field, s):
    """s: settings, see the cars. Positions of the console follow the profile `console` (z, y) seen from the side."""
    get = s.get
    parts = c.both(c.shell(field, openings(car), s["room"], s["floor"], belt=s["belt"], upper=get("upper", "HEADLINER"), lower="DOOR_PANEL", cell=.02))
    parts += c.pillar(field, s["pillar"], .055, .026, get("upper", "HEADLINER"))
    parts += c.floor(field, (s["pedals"][1] + .02, s["back"]), s["floor"], s["floor_x"], s["tunnel"], "CARPET")
    x, y, z = car.WHEEL_AT
    # Dashboard with a nook for the instruments and one for the middle.
    face = s["face"]                                        # z of its front at instrument height
    cuts = [c.moved(c.box((s["cluster"][2] + .02, s["cluster"][3] + .06, .10), .018), (x, s["cluster"][0] + .01, s["cluster"][1] + .040))]
    parts.append(c.dash(field, s["dash"], s["dash_width"], [], cuts, get("dash_material", "DASH")))
    cy, cz, cw, ch = s["cluster"]
    if get("cowl", True):
        parts.append(c.cowl((x, cy - ch / 2 - .01), cw / 2 + .035, ch + .055, cz + .075, cz - .16, power=get("cowl_power", 2.8), material=get("dash_material", "DASH")))
    lean = rotation(x=-14)
    parts.append(placed(block((cw, ch, .010), "TRIM_GLOSS", .006, 1), (x, cy, cz - .010), lean))
    at = lambda dx, dy: np.array([x, cy, cz]) + lean @ np.array([dx, dy, 0])
    needles, lcd = [], None
    for dx, dy, radius, picture, kind, *scale in s["dials"]:
        ring, needle = c.gauge(at(dx, dy), radius, picture, lean, get("ring", "TRIM_GLOSS"), needle="NEEDLE" if kind else None)
        parts += ring
        if kind:
            top, sweep_deg = scale
            needles.append({**needle, "kind": kind, "zero": -sweep_deg / 2, "step": sweep_deg / top, "min": 0, "max": top})
    if "lcd" in s:
        dx, dy, w, h = s["lcd"]
        lcd = placed(plate((0, 0, .0005), w, h, (0, 0, 1), "DISPLAY"), at(dx, dy), lean)
    for dx, dy, w, h, picture in get("panes", []):
        parts.append(placed(plate((0, 0, .0004), w, h, (0, 0, 1), picture), at(dx, dy), lean))
    parts += c.column(car.WHEEL_AT, car.WHEEL_TILT, .24)
    # Middle of the dashboard: screen, vents, keys.
    if "screen" in s:                                       # older cars have none
        mx, my, mz, mw, mh, mturn, mlean = s["screen"]
        way = rotation(y=mturn) @ rotation(x=-mlean)
        parts.append(placed(block((mw + .020, mh + .018, .014), "TRIM_GLOSS", .006, 2), (mx, my, mz), way))
        parts.append(placed(plate((0, 0, .0076), mw, mh, (0, 0, 1), "SCREEN_MAP"), (mx, my, mz), way))
    for vx, vy, vz, w, h in s["vents"]:
        turn = rotation(y=0, x=-8)
        parts += c.round_vent((vx, vy, vz), w / 2, turn, get("vent_ring", "CHROME")) if h == 0 else c.vent((vx, vy, vz), (w, h), turn, max(2, int(h / .013)), get("vent_ring", "TRIM_GLOSS"), upright=max(1, int(w / .05)))
    kx, ky, kz, count, pitch, klean = s["keys"]
    turn = rotation(x=-klean)
    for i in range(count):
        parts += c.button((kx + (i - (count - 1) / 2) * pitch, ky, kz), (pitch * .82, .014), turn, "SWITCH_RED" if i == count // 2 and count % 2 else "SWITCH", height=.005)
    for kx, ky, kz, r, klean in get("knobs", []):
        parts += c.knob((kx, ky, kz), r, .016, rotation(x=-klean), get("knob", "KNOB"))
    # Trim strip across the passenger's side.
    for dy, h, m in s["strip"]:
        x0, x1 = s["strip_x"]
        parts.append(block((x1 - x0, h, .012), m, min(.004, h * .4), 2, ((x0 + x1) / 2, dy, s["strip_z"]), rotation(x=-4)))
    # Console; a car with its driver in the middle carries it beside the seat.
    first = len(parts)
    hw = s["tunnel"][0]
    top = s["console"]
    side = prism(outline(top + [(top[-1][0], s["tunnel"][1] - .06), (top[0][0], s["tunnel"][1] - .06)], r=.012), SIDE, -.3, .3)
    body = common(side, prism(outline([(-hw, .1), (-hw + .018, .9), (hw - .018, .9), (hw, .1)], r=.01), FRONT, -1.2, 1.2), k=.022)
    zs, ys = [p[0] for p in top], [p[1] for p in top]
    parts.append(c.console(body, (-hw - .02, s["tunnel"][1] - .04, min(zs) - .02), (hw + .02, max(ys) + .02, max(zs) + .02), get("console_material", "CONSOLE")))
    height = lambda q: float(np.interp(q, zs, ys))
    slope = lambda q: np.degrees(np.arctan2(height(q + .03) - height(q - .03), .06))
    sz = s["shifter"][0]
    parts.append(placed(block((hw * 1.45, .004, .16), get("console_trim", "TRIM_GLOSS"), .0015, 1), (0, height(sz) + .001, sz), rotation(x=-slope(sz))))
    parts += c.shifter((0, height(sz) + .002, sz), s["shifter"][1], 14)
    for q, dx, kind in s["controls"]:
        turn = rotation(x=-90 - slope(q))
        p = (dx, height(q) + .002, q)
        parts += c.knob(p, .017, .014, turn, "KNOB") if kind == "knob" else c.toggle(p, turn) if kind == "toggle" else c.button(p, (.026, .018), turn, "SWITCH_RED" if kind == "red" else "SWITCH", height=.005)
    cup = get("cups")
    for dx in (-.036, .036) if cup is not None else ():
        parts.append(c.lathe_y([(-.050, 0), (-.050, .029), (.003, .032), (.005, .036), (.001, .038)], "TRIM_GLOSS", (dx, height(cup), cup)))
    if "armrest" in s:
        az, al = s["armrest"]
        parts.append(block((hw * 1.7, .045, al), "LEATHER", .016, 3, (0, height(az) + .018, az)))
    if get("brake_lever"):
        q = s["brake_lever"]
        parts.append(tube([(-.045, height(q + .1) + .01, q + .10), (-.045, height(q) + .035, q), (-.045, height(q) + .060, q - .10)], [.010] * 9 + [.014] * 8, "LEATHER", 10, bend=8, caps=True))
        parts.append(c.lathe_y([(0, .007), (.016, .007), (.017, 0)], "CHROME", (-.045, height(q) + .062, q - .10)))
    parts[first:] = [placed(p, (get("console_x", 0), 0, 0)) for p in parts[first:]]
    # Seats.
    hip = s["hip"]
    for p in get("seats", [hip, (-hip[0], hip[1], hip[2])]):
        chair, frame = c.seat(p, get("recline", 22), get("seat_back", "LEATHER"), get("cloth", "ALCANTARA"), get("cloth_edge", "LEATHER"), get("seat_width", .250), get("bolster", .085), racing=get("racing_seats", False), inserts=get("stitch", "STITCH"))
        parts += tuck(field, chair, .05)
        if p[0] == 0:
            parts += c.harness(p, frame, (p[1] + .62, p[2] + .50), get("belts", "BELT"))
            continue
        outer = -1 if p[0] < 0 else 1
        px = abs(on_surface(field, [(outer * 1.15, s["belt"] + .05, s["pillar_z"])], (-outer, 0, 0), 0, .7)[0][0]) - .06
        parts += c.belt3(p, frame, outer, (outer * px, s["belt"] + .10, s["pillar_z"]), get("belts", "BELT"))
    if get("bench"):
        by, bz = s["bench"]
        for sgn in (-1, 1):
            chair, _ = c.seat((sgn * .30, by, bz), 27, "LEATHER", get("cloth", "ALCANTARA"), get("cloth_edge", "LEATHER"), .235, .035, racing=False, inserts=get("stitch", "STITCH"))
            # Low backs that stay below the rear window.
            for p in chair:
                v = p["vertices"].copy()
                v[:, 1] = by + (v[:, 1] - by) * .74
                parts += tuck(field, [{**p, "vertices": v}], .07)
    parts.append(c.sheet_facing([[(q, s["floor"], s["back"]), (q, s["belt"] - .12, s["back"] + .04), (q, s["belt"] - .04, s["room"][1] - .02)] for q in np.linspace(-s["floor_x"], s["floor_x"], 7)], "CARPET", (0, .5, -1)))
    # Doors.
    z0, z1 = s["door"]
    for sgn in (-1, 1):
        def skin(yy, zz):
            return on_surface(field, [(sgn * 1.15, yy, zz)], (-sgn, 0, 0), 0, .7)[0][0] - sgn * .03
        q = np.linspace(z0, z1, 9)
        b = s["belt"]
        row = lambda pts: [[(skin(yy, k) - sgn * d, yy, k) for yy, d in pts] for k in q]
        parts.append(c.sheet_facing(row([(b - .25, .004), (b - .265, .066), (b - .295, .070), (b - .335, .030), (b - .37, .004)]), "LEATHER", (-sgn, .5, 0)))
        parts.append(c.sheet_facing(row([(b - .045, .004), (b - .065, .020), (b - .125, .022), (b - .15, .004)]), get("door_trim", "TRIM_GLOSS"), (-sgn, .2, 0)))
        parts.append(c.sheet_facing(row([(b - .155, .006), (b - .170, .012), (b - .235, .012), (b - .25, .006)]), get("door_cloth", "ALCANTARA"), (-sgn, .1, 0)))
        m = z0 + (z1 - z0) * .30
        parts.append(placed(block((.012, .020, .095), "CHROME", .004, 2), (skin(b - .1, m) - sgn * .030, b - .095, m)))
        for k in range(3):
            parts.append(block((.014, .007, .024), "SWITCH", .002, 1, (skin(b - .26, m) - sgn * .048, b - .262, m - .01 + .034 * k)))
        for (yy, zz, r) in ((b - .50, z0 + .12, .080), (b - .10, z0 + .02, .022)):
            turn = rotation(y=-90 * sgn)
            p = (skin(yy, zz) - sgn * .004, yy, zz)
            parts.append(placed(c.turned(lathe([(0, r), (.006, r * .97), (.006, r * .86)], get("ring", "TRIM_GLOSS"), 24, axis=2)), p, turn))
            parts.append(placed(c.turned(lathe([(.003, r * .87), (.008, r * .4), (.010, 0)], "SPEAKER", 24, axis=2)), p, turn))
    parts += c.pedals(hip[0] - .02, *s["pedals"], manual=s["shifter"][1] == "ball")
    # Visors, lamp, mirror.
    vy, vz, vl = s["visor"]
    for sgn in (-1, 1):
        parts += tuck(field, [placed(block((.38, .012, .13), get("upper", "HEADLINER"), .005, 2), (sgn * .31, vy, vz), rotation(x=vl, z=-sgn * 2))], .035)
    parts.append(block((.11, .018, .09), "TRIM", .006, 2, (0, vy + .008, vz + .09)))
    for k in (-.025, .025):
        parts.append(block((.022, .004, .018), "LABEL_WHITE", .001, 1, (k, vy - .002, vz + .09)))
    body, glass = c.centre_mirror(*s["mirror"])
    parts += body
    for extra in get("extra", []):
        parts += extra if isinstance(extra, list) else [extra]
    wheel, _ = c.steering_wheel(s["wheel"], s["wheel_radius"], get("grip_size", .0165), get("grip", "LEATHER"), badge=(.0, .040), spokes=get("spokes", "SPOKE"), accent=get("accent", "STRIPE"))
    for sgn in (-1, 1):
        for k in range(2):
            for j in range(2):
                wheel += [placed(p, (0, 0, .003)) for p in c.button((sgn * (.078 + .024 * j), .006 - .015 * k, 0), (.018, .010), None, "SWITCH", height=.003)]
    for dx, dy, colour in get("wheel_keys", []):
        wheel += c.button((dx, dy, .006), .011, cap=colour) if colour.startswith("SWITCH") else c.knob((dx, dy, .006), .013, .012, material=colour)
    return {"parts": parts, "wheel": wheel, "lcd": lcd, "needles": needles, "mirror": glass}
