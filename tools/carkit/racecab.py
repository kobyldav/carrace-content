"""Cockpit of a racing coupe: cage, one seat, switch panel, wheel with display. Every car sets its own shapes and colours."""
import numpy as np

from . import cabin as c
from .body import FRONT, SIDE, TOP, glazing_front, glazing_side, outline
from .field import prism, rotation
from .fittings import on_surface
from .part import placed
from .solid import block, extrude, lathe, plate, shape_points, smooth_path, sweep, tube


def openings(car):
    """Windows of the car for the inner shell, from the outlines it already has."""
    side = lambda a, b: np.maximum.reduce([car.WINDOW(a, b)] + [-q(a, b) for q in car.PILLARS]) + .006
    rows = [(lambda a, b: car.SCREEN(a, b) + .016, FRONT, glazing_front(car.SCREEN_BACK, car.SCREEN_LOW)), (side, SIDE, glazing_side())]
    if getattr(car, "REAR", None) is not None:
        rows.append((lambda a, b: car.REAR(a, b) + .012, getattr(car, "REAR_AXES", TOP), lambda v, n: (v[:, 1] > .7) & (n[:, 1] > .2) & (v[:, 2] > .2)))
    return rows


def build(car, field, s):
    """s: settings
    room (z0, z1), floor y, floor_x, belt, tunnel (half, y), hip (x, y, z), dash (side view), dash_width, pod (y, z, w, h),
    panel (x, y, z, w, h, turn, tilt), hoop z, roof y, rail x, pillar points, pedals (y, z), wheel options, colours.
    """
    from .body import onto
    parts = c.both(c.shell(field, openings(car), s["room"], s["floor"], belt=s["belt"], upper=s.get("upper", "CAGE_WHITE"), lower=s.get("lower", "CARBON_FIBER"), cell=.02))
    parts += c.pillar(field, s["pillar"], .045, .026, s.get("upper", "CAGE_WHITE"))
    z0, z1 = s["room"]
    parts += c.floor(field, (s["pedals"][1] + .02, s["back"]), s["floor"], s["floor_x"], s["tunnel"], s.get("floor_material", "CARBON_FIBER"))
    # Wall behind the seat.
    parts.append(c.sheet_facing([[(x, s["floor"], s["back"]), (x, s["belt"] - .16, s["back"] + .01), (x, s["belt"] - .02, s["back"] + .10)] for x in np.linspace(-s["floor_x"], s["floor_x"], 7)], s.get("wall", "CARBON_FIBER"), (0, .4, -1)))
    # Dashboard: one light moulding, a pod for the display behind the wheel and the switch panel.
    x, y, z = car.WHEEL_AT
    parts.append(c.dash(field, s["dash"], s["dash_width"], material=s.get("dash_material", "SUEDE_DASH")))
    (py, pz, pw, ph) = s["pod"]
    tilt = rotation(x=-14)
    parts += [placed(block((pw + .03, ph + .03, .05), "CARBON_FIBER", .012, 3, (0, 0, -.03)), (x, py, pz), tilt)]
    leds, lcd = [], None
    lcd = placed(plate((0, 0, .0), pw, ph, (0, 0, 1), "DISPLAY"), (x, py, pz - .004), tilt)
    n = 12
    limit = car.PHYSICS["redline_rpm"]
    for i in range(n):
        colour = [(.1, 1, .2), (1, .75, .05), (1, .08, .05), (.15, .35, 1)][min(3, i * 4 // n)]
        bead = placed(block((.0085, .006, .004), "LED_OFF", .0015, 1), np.array([x, py, pz]) + tilt @ np.array([(i - (n - 1) / 2) * .0125, ph / 2 + .009, -.003]), tilt)
        leds.append({"parts": [bead], "rpm": round(limit * (.72 + .25 * i / (n - 1))), "blink": round(limit * .985), "hz": 12, "color": colour})
    # Switch panel in the middle.
    qx, qy, qz, qw, qh, turn, lean = s["panel"]
    way = rotation(y=turn) @ rotation(x=-lean)
    parts.append(placed(extrude(shape_points("box", qw, qh, r=.014), .030, "CARBON_FIBER", .003), (qx, qy, qz), way))
    colours = s.get("switches", ["SWITCH_RED", "SWITCH_GREEN", "SWITCH_BLUE", "SWITCH_YELLOW", "SWITCH", "LABEL_WHITE"])
    columns = 4
    for i in range(columns):
        px = (i - (columns - 1) / 2) * qw / (columns + .4)
        at = lambda yy: np.array([qx, qy, qz]) + way @ np.array([px, yy, 0])
        parts += c.toggle(at(qh * .36), way, guard=i == 0)
        parts += c.button(at(qh * .18), .0085, way, cap=colours[i % len(colours)])
        parts += c.button(at(qh * .03), .0085, way, cap=colours[(i + 3) % len(colours)])
        parts += c.knob(at(-qh * .16), .012, .014, way, grip=1)
        parts.append(placed(block((qw / columns * .72, .010, .001), "LABEL_WHITE" if i % 2 else "SWITCH_YELLOW", .0003, 1), at(-qh * .27), way))
        parts += c.button(at(-qh * .38), (qw / columns * .7, .016), way, cap=colours[(i + 1) % len(colours)])
    # Fire and master switches on the tunnel, brake balance, gear or radio box.
    tx, ty = s["tunnel"][0], s["tunnel"][1]
    parts.append(block((.13, .055, .19), "TRIM", .008, 2, (0, ty + .025, qz + .30)))
    parts += c.knob((-.03, ty + .053, qz + .26), .020, .022, rotation(x=-90), "SWITCH_RED", grip=1)
    parts += c.toggle((.03, ty + .053, qz + .25), rotation(x=-90), True) + c.button((.03, ty + .053, qz + .33), .012, rotation(x=-90), cap="SWITCH_YELLOW")
    parts.append(tube([(-.05, ty + .05, qz + .36), (-.05, ty + .09, qz + .34), (-.05, ty + .11, qz + .28)], .006, "STEEL", 8))
    # Seat, belts, head guards.
    hip = s["hip"]
    seat, frame = c.seat(hip, s.get("recline", 24), "CARBON_FIBER", s.get("cloth", "ALCANTARA"), s.get("cloth_edge", "ALCANTARA"), .250, .120, inserts=s.get("stitch", "STITCH"))
    parts += seat + c.harness(hip, frame, (hip[1] + .46, s["hoop"] - .02), s.get("belts", "BELT"))
    head = frame["path"][-4]
    for sgn in (-1, 1):
        parts.append(placed(extrude([(-.13, -.10), (.10, -.12), (.13, .02), (.09, .11), (-.09, .12)], .030, "CARBON_FIBER", .008), head + [sgn * (.175 if sgn < 0 else .145), -.02, -.02], rotation(y=90)))
        parts.append(placed(extrude([(-.11, -.08), (.08, -.10), (.11, .02), (.07, .09), (-.08, .10)], .020, s.get("cloth", "ALCANTARA"), .008), head + [sgn * .150 + (0 if sgn < 0 else -.012), -.02, -.02], rotation(y=90)))
    # Cage: main hoop, front legs along the pillars, roof cross, door bars, back stays.
    hz, ry, rx = s["hoop"], s["roof"], s["rail"]
    sx, fl = s["floor_x"] - .05, s["floor"] + .02
    a = np.array(s["pillar"][0], float)
    b = np.array(s["pillar"][-1], float)
    inside = lambda q, d=.040: np.array([q[0] - d, q[1] - d * .6, q[2] + d * .4])
    leg = [inside(q) for q in np.asarray(s["pillar"], float)]
    lines = [[(-sx, fl, hz), (-sx, s["belt"] - .1, hz), (-rx - .02, ry - .10, hz), (-rx + .09, ry, hz), (0, ry + .008, hz), (rx - .09, ry, hz), (rx + .02, ry - .10, hz), (sx, s["belt"] - .1, hz), (sx, fl, hz)],
             [(-sx, s["belt"] - .10, hz), (sx, s["belt"] - .10, hz)], [(-rx, ry - .06, hz), (sx - .05, fl + .02, hz + .02)], [(rx, ry - .06, hz), (-sx + .05, fl + .02, hz + .02)]]
    for sgn in (-1, 1):
        m = np.array([sgn, 1, 1])
        front = [np.array([sx - .01, fl, leg[0][2] + .06]), np.array([sx + .0, leg[0][1] - .22, leg[0][2] + .05]), leg[0] - [.01, .02, -.02]] + leg[1:-1] + [np.array([rx - .015, ry - .01, leg[-1][2] + .06]), np.array([rx - .02, ry - .008, hz - .06]), np.array([rx - .02, ry - .02, hz])]
        lines.append([q * m for q in front])
        lines.append([np.array([sx, s["belt"] - .22, leg[0][2] + .06]) * m, np.array([sx + .025, fl + .22, (leg[0][2] + hz) / 2]) * m, np.array([sx, fl + .10, hz]) * m])
        lines.append([np.array([sx, fl + .10, leg[0][2] + .06]) * m, np.array([sx + .025, fl + .24, (leg[0][2] + hz) / 2]) * m, np.array([sx, s["belt"] - .16, hz]) * m])
        lines.append([np.array([rx - .03, ry - .05, hz]) * m, np.array([rx - .10, s["belt"] - .08, min(z1, hz + .62)]) * m])
    front_z = leg[-1][2] + .06
    lines += [[(-rx + .02, ry - .012, front_z), (0, ry + .002, front_z - .02), (rx - .02, ry - .012, front_z)], [(-sx, leg[0][1] - .16, leg[0][2] + .06), (sx, leg[0][1] - .16, leg[0][2] + .06)]]
    if s.get("roof_cross", True):
        lines += [[(-rx + .05, ry - .008, front_z), (rx - .06, ry - .008, hz)], [(rx - .05, ry - .008, front_z), (-rx + .06, ry - .008, hz)]]
    # Nothing pokes through the skin: push the tubes inwards where they come too close.
    from .field import evaluate, gradient
    fitted = []
    for line in lines:
        q = smooth_path(np.asarray(line, float), 6)
        for _ in range(4):
            over = np.maximum(evaluate(field, q) + .050, 0)
            q = q - gradient(field, q, .01) * over[:, None]
        fitted.append(q[::2] if len(q) % 2 else q)
    lines = fitted
    parts += c.cage(lines, .0165, s.get("cage", "CAGE"))
    # Padding beside the driver's head.
    parts.append(tube([np.array([-rx + .02, ry - .012, hz - .30]), np.array([-rx + .02, ry - .012, hz - .08])], .030, "RUBBER", 10, smooth=False, caps=True))
    # Doors: carbon panel with a pocket and a strap; net on the driver's side.
    for sgn in (-1, 1):
        def skin(yy, zz):
            return on_surface(field, [(sgn * 1.15, yy, zz)], (-sgn, 0, 0), 0, .7)[0][0] - sgn * .03
        zs = np.linspace(leg[0][2] + .12, hz - .10, 7)
        yb = s["belt"] - .06
        parts.append(c.sheet_facing([[(skin(yb, q) - sgn * .004, yb, q), (skin(yb - .05, q) - sgn * .022, yb - .035, q), (skin(yb - .2, q) - sgn * .022, yb - .20, q), (skin(yb - .24, q) - sgn * .004, yb - .235, q)] for q in zs], s.get("door", "CARBON_FIBER"), (-sgn, .2, 0)))
        parts.append(sweep([(-.014, -.0015), (.014, -.0015), (.014, .0015), (-.014, .0015)], smooth_path([(skin(yb - .1, q) - sgn * d, yb - .1 + h, q) for q, h, d in ((zs[2], .02, .024), (zs[2] + .05, 0, .050), (zs[2] + .13, -.004, .052), (zs[2] + .19, .012, .024))], 4), s.get("accent", "STRIPE"), up=(-sgn, 0, 0)))
    for k in range(5):
        yy = s["belt"] - .02 + k * .045
        parts.append(tube([(-rx - .09 + k * .012, yy, hz - .40 + k * .02), (-rx - .09 + k * .012, yy, hz - .04)], .0045, s.get("net", "BELT"), 6, smooth=False))
    # Pedal box, foot rest, extinguisher, air hose, drink bottle.
    parts += c.pedals(hip[0] - .02, s["pedals"][0], s["pedals"][1])
    parts.append(block((.42, .05, .16), "STEEL", .006, 1, (hip[0], s["floor"] + .03, s["pedals"][1] - .02)))
    if s.get("codriver"):
        # Second seat with belts and a foot plate; the extinguisher lies behind it.
        other = (-hip[0], hip[1] - .02, hip[2] + .04)
        seat, frame = c.seat(other, s.get("recline", 24) + 3, "CARBON_FIBER", s.get("cloth", "ALCANTARA"), s.get("cloth_edge", "ALCANTARA"), .250, .120, inserts=s.get("stitch", "STITCH"))
        parts += seat + c.harness(other, frame, (other[1] + .46, s["hoop"] - .02), s.get("belts", "BELT"))
        parts.append(placed(block((.34, .012, .26), "STEEL", .004, 1), (-hip[0], s["floor"] + .10, s["pedals"][1] + .10), rotation(x=38)))
    for at, height, lean, knob in s.get("levers", ()):
        # Upright levers beside the wheel: sequential gears and the hydraulic hand brake.
        at = np.array(at, float)
        top = at + [0, height * np.cos(np.radians(lean)), height * np.sin(np.radians(lean))]
        parts.append(tube([at, (at + top) / 2 + [0, 0, .006], top], .009, "STEEL", 10, smooth=False))
        parts.append(tube([top - (top - at) * .30, top + (top - at) * .04], .016, knob, 12, smooth=False, caps=True))
        parts.append(block((.050, .060, .110), "TRIM", .008, 2, at))
    parts += c.extinguisher((-hip[0], s["floor"] + .075, hip[2] + (.42 if s.get("codriver") else -.05)))
    parts.append(tube([(.15, ty + .10, qz - .05), (.16, ty + .12, qz + .12), (-.02, ty + .17, qz + .42), (hip[0] + .28, hip[1] + .25, hip[2] + .20)], .026, "RUBBER", 12))
    if not s.get("codriver"):
        parts.append(placed(block((.16, .10, .22), "TRIM", .010, 2), (-hip[0], s["floor"] + .06, hip[2] + .36)))
    for k, colour in enumerate(("SWITCH_BLUE", "SWITCH_RED", "SWITCH_YELLOW")):
        parts.append(tube([(-hip[0] - .06 + k * .02, s["floor"] + .11, hip[2] + .30), (-hip[0] - .10 + k * .02, s["floor"] + .13, hip[2] + .12), (.18 + k * .015, s["floor"] + .05, hip[2] - .3), (.20 + k * .015, qy - .10, qz - .06)], .0045, colour, 6))
    # Outside: intercom box, roof hatch frame and mirror.
    mirror_at, mirror_size, mirror_turn = s["mirror"]
    body, glass = c.centre_mirror(mirror_at, mirror_size, mirror_turn, (0, .06, -.03))
    parts += body
    parts.append(placed(extrude(shape_points("box", .30, .26, r=.03), .006, "TRIM_GLOSS", .002, holes=[shape_points("box", .26, .22, r=.025)]), (0, ry + .012, (hz + front_z) / 2), rotation(x=90)))
    parts += c.column(car.WHEEL_AT, car.WHEEL_TILT, .26, stalks=False, material="CARBON_FIBER")
    buttons = s.get("wheel_buttons") or [((sx_ * bx, by), "button", colours[(k + (sx_ > 0) * 3) % len(colours)]) for sx_ in (-1, 1) for k, (bx, by) in enumerate(((.092, .052), (.100, .026), (.098, -.002)))] + [((-.055, -.052), "knob", "SWITCH_BLUE"), ((0, -.056), "knob", "SWITCH_YELLOW"), ((.055, -.052), "knob", "SWITCH_RED")]
    wheel, _ = c.steering_wheel(s.get("wheel", "gt3"), s.get("wheel_radius", .178), rim=s.get("grip", "ALCANTARA_RIM"), buttons=buttons, badge=(.012, .044) if s.get("badge", True) else None)
    return {"parts": parts, "wheel": wheel, "lcd": lcd, "leds": leds, "needles": [], "mirror": glass}
