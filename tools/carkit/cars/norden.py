"""Norden RS: a rear-engined road racer with a flat six and a big wing. Our own design in the style of its class."""
import numpy as np

from ..body import FRONT, SIDE, TOP, Skin, from_above, from_behind, from_front, glazing_front, glazing_side, onto, outline, right_side
from ..field import Loft, cut, cylinder, face, mirror, smax, smin, oval, spline, tubes, view
from ..fittings import axes_of, block, floor_plate, handle, lamp_bowl, lamp_unit, on_surface, lathe, mirror_unit, pipe, rotation, sheet, side_plate, smooth_path, wing, wiper
from ..part import placed
from ..pack import set_cg
from ..solid import flipped, outward
from .. import textures

FZ, RZ = -1.2285, 1.2285
FR, RR = 0.350, 0.367
FT, RT = 0.790, 0.785          # half track
FW, RW = 0.275, 0.335


def shape():
    lower = Loft([
        [(-2.32, 0, .10), (2.4, 0, .16)],
        [(-2.32, .60, .10), (-1.7, .78, .10), (0, .80, .10), (1.7, .80, .13), (2.4, .70, .24)],
        [(-2.32, .84, .16), (-1.7, .915, .16), (-1.23, .925, .16), (-.62, .895, .155), (.5, .915, .17), (1.23, .95, .19), (1.8, .93, .26), (2.4, .84, .34)],
        [(-2.32, .86, .34), (-1.7, .925, .36), (-1.23, .935, .38), (-.70, .885, .37), (-.2, .872, .36), (.45, .885, .36), (.85, .925, .40), (1.23, .945, .42), (1.8, .93, .45), (2.4, .84, .48)],
        [(-2.32, .84, .50), (-1.7, .90, .54), (-1.23, .905, .60), (-.70, .872, .60), (-.2, .866, .60), (.45, .876, .60), (.85, .905, .62), (1.23, .925, .64), (1.8, .90, .62), (2.4, .82, .60)],
        [(-2.32, .74, .57), (-1.95, .78, .60), (-1.6, .80, .66), (-1.23, .81, .72), (-.70, .822, .785), (-.2, .826, .80), (.45, .84, .82), (.85, .86, .83), (1.23, .87, .83), (1.7, .85, .78), (2.4, .78, .69)],
        [(-2.32, .60, .585), (-1.95, .62, .625), (-1.6, .63, .69), (-1.23, .64, .76), (-.70, .71, .855), (-.2, .745, .88), (.45, .755, .90), (.85, .77, .905), (1.23, .77, .89), (1.7, .73, .83), (2.4, .66, .715)],
        [(-2.32, .40, .592), (-1.95, .42, .640), (-1.6, .43, .705), (-1.23, .45, .778), (-.70, .54, .885), (-.2, .58, .90), (.85, .60, .92), (1.23, .60, .905), (1.7, .56, .85), (2.4, .50, .735)],
        [(-2.32, .20, .600), (-1.95, .21, .652), (-1.6, .22, .722), (-1.23, .23, .796), (-.70, .27, .905), (0, .3, .92), (.85, .30, .93), (1.23, .30, .92), (1.7, .28, .87), (2.4, .26, .745)],
        [(-2.32, 0, .602), (-1.95, 0, .656), (-1.6, 0, .728), (-1.23, 0, .803), (-.70, 0, .915), (0, 0, .93), (.85, 0, .935), (1.23, 0, .925), (1.7, 0, .875), (2.4, 0, .75)],
    ], tight=[0, .5, .5, 0, 0, 0, 0, 0, 0, 0])
    # The wings are separate volumes: a tube over each front wheel that ends in the lamp, a wider one behind.
    front_wing = tubes([(.655, .545, -1.90, .150), (.690, .588, -1.60, .178), (.708, .618, -1.25, .194), (.708, .655, -.85, .183), (.70, .71, -.35, .14)])
    haunch = tubes([(.70, .70, .10, .13), (.715, .705, .7, .185), (.730, .695, 1.2, .218), (.715, .655, 1.7, .205), (.67, .60, 2.05, .17)])
    zf = spline([(.05, -2.15), (.10, -2.20), (.2, -2.235), (.35, -2.25), (.47, -2.245), (.55, -2.20), (.62, -2.10), (.75, -1.9), (.9, -1.7)])
    zr = spline([(.1, 2.04), (.2, 2.13), (.32, 2.20), (.45, 2.235), (.58, 2.235), (.68, 2.25), (.755, 2.265), (.80, 2.24), (.95, 2.1)])
    front = face(lambda x, y: zf(y) + .36 * np.clip(np.abs(x) / .92, 0, 1.2) ** 2.6, -1, .35)
    rear = face(lambda x, y: zr(y) - .30 * np.clip(np.abs(x) / .92, 0, 1.2) ** 2.6, 1, .3)

    def bend(p):
        x, z = np.abs(p[:, 0]), p[:, 2]
        w = np.clip((.15 - z) / .6, 0, 1)
        r = np.clip((z - .5) / .8, 0, 1)
        return z - w * w * (3 - 2 * w) * .42 * x ** 2 + r * r * (3 - 2 * r) * .22 * x ** 2

    top = spline([(-1.05, .78), (-.82, .895), (-.45, 1.105), (-.10, 1.245), (.17, 1.286), (.42, 1.278), (.78, 1.213), (1.15, 1.103), (1.55, .965), (2.0, .805), (2.2, .73)])
    zs = [-1.05, -.82, -.45, -.10, .17, .42, .78, 1.15, 1.55, 2.2]

    def line(xs, down):
        return [(z, x, top(z) - d) for z, x, d in zip(zs, xs, down)]

    cabin = Loft([
        [(-1.05, 0, .5), (2.2, 0, .5)],
        [(-1.05, .78, .5), (.5, .80, .5), (1.2, .74, .5), (2.2, .60, .5)],
        [(-1.05, .78, .73), (-.82, .775, .80), (-.2, .782, .87), (.5, .782, .895), (1.0, .765, .88), (1.5, .69, .80), (2.2, .60, .66)],
        [(-1.05, .74, .755), (-.82, .745, .85), (-.45, .715, .99), (-.10, .672, 1.08), (.17, .660, 1.10), (.42, .660, 1.095), (.78, .665, 1.045), (1.15, .67, .955), (1.55, .65, .85), (2.2, .5, .68)],
        line([.69, .70, .635, .575, .555, .552, .560, .585, .60, .45], [.012, .020, .052, .066, .070, .070, .068, .062, .055, .02]),
        line([.52, .53, .475, .425, .405, .402, .410, .43, .44, .33], [.005, .008, .018, .023, .025, .026, .026, .024, .02, .01]),
        line([.2] * 10, [.001, .002, .003, .0035, .004, .004, .004, .004, .003, .001]),
        line([0] * 10, [0] * 10),
    ], bend=bend, tight=[0, 0, 0, .25, .15, 0, 0, 0])

    def body(p):
        d = smin(lower(p), front_wing(p), .055)
        d = smin(d, haunch(p), .09)
        d = smax(smax(d, front(p), .13), rear(p), .05)
        d = smin(d, cabin(p), .05)
        # Lips round the wheel openings.
        for z, r, h in ((FZ, FR, .016), (RZ, RR, .014)):
            q = np.hypot(p[:, 2] - z, p[:, 1] - r)
            d = d - h * np.exp(-((q - .415) / .035) ** 2) * np.clip((p[:, 0] - .70) / .12, 0, 1) * np.clip((.86 - p[:, 1]) / .1, 0, 1)
        return d

    arches = [cylinder((.98, FR, FZ), .392, .42), cylinder((1.0, RR, RZ), .405, .44)]
    return mirror(cut(body, *arches, k=.010))


LAMP = (.660, .648, -1.965)
LAMP_WAY = (.40, .52, -.80)


def bodywork(cell=.006):
    """The outer skin, cut into panels, glass, lamps and inlets. Right half."""
    field = shape()
    s = Skin(field, (0, .02, -2.5), (1.08, 1.4, 2.45), cell)
    # Wheel houses: the inside of the openings is dark plastic.
    for z, r, cut_r in ((FZ, FR, .392), (RZ, RR, .405)):
        s.take_value("house%d" % (z > 0), "paint", np.hypot(s.parts["paint"]["vertices"][:, 2] - z, s.parts["paint"]["vertices"][:, 1] - r) - cut_r - .0035, None, "LINER")

    # --- glass
    screen = outline([(-.3, .925), (.35, .932), (.60, .955), (.665, .985), (.615, 1.10), (.535, 1.195), (.46, 1.222), (.25, 1.238), (-.3, 1.243)], r=.045)
    ahead = glazing_front(.15, .85)
    s.take("frit", "paint", screen, FRONT, ahead, "TRIM_GLOSS")
    s.take("screen", "frit", screen, FRONT, None, "GLASS_FRONT", grow=-.026)
    window = outline([(-.60, .935), (-.52, 1.00), (-.33, 1.115), (-.13, 1.190), (.08, 1.222), (.32, 1.222), (.58, 1.180), (.82, 1.103), (1.02, 1.010), (1.06, .975), (1.00, .955), (.60, .940), (0, .925)], r=.012)
    s.take("side", "paint", window, SIDE, glazing_side(.4, .3), "TRIM_GLOSS")
    pillar = outline([(.40, .8), (.455, .8), (.405, 1.3), (.345, 1.3)])
    door_glass = lambda a, b: np.maximum(window(a, b), -pillar(a, b))
    s.take("side_glass", "side", door_glass, SIDE, None, "GLASS_SIDE", grow=-.016)
    back = outline([(-.3, .60), (.36, .62), (.44, .66), (.475, .80), (.47, 1.12), (.43, 1.30), (.36, 1.345), (-.3, 1.37)], r=.03)
    s.take("back", "paint", back, TOP, from_above(.9, .3), "TRIM_GLOSS")
    s.take("back_glass", "back", back, TOP, None, "GLASS_REAR", grow=-.022)

    # --- lamps
    lamp = oval(.116, .148, 2.15, 24)
    face_of = lambda name: s.parts[name]["vertices"]
    near = lambda v, n: (np.linalg.norm(v - np.array(LAMP), axis=1) < .26) & (n @ (np.array(LAMP_WAY) / np.linalg.norm(LAMP_WAY)) > .2)
    s.take_value("lamp_ring", "paint", view(LAMP, LAMP_WAY, lamp)(face_of("paint")), near, "TRIM_GLOSS")
    s.take_value("lamp_glass", "lamp_ring", view(LAMP, LAMP_WAY, lamp)(face_of("lamp_ring")) + .008, None, "LENS")

    # --- nose
    dark = outline([(-.3, .438), (.60, .452), (.735, .448), (.775, .40), (.86, .15), (.84, .05), (-.3, .05)], r=.018)
    s.take("chin", "paint", dark, FRONT, lambda v, n: (v[:, 2] < -1.70) & (n[:, 2] < .1), "TRIM")
    mouth = outline([(-.3, .372), (.42, .378), (.475, .355), (.445, .205), (.40, .188), (-.3, .180)], r=.02)
    s.take("mouth", "chin", mouth, FRONT, from_front(), "MESH")
    s.sink("mouth", .055, "MESH", "TRIM_GLOSS")
    cheek = outline([(.535, .372), (.70, .368), (.735, .33), (.765, .20), (.56, .195), (.525, .22)], r=.018)
    s.take("cheek", "chin", cheek, FRONT, from_front(0), "MESH")
    s.sink("cheek", .05, "MESH", "TRIM_GLOSS")
    drl = outline([(.475, .420), (.735, .420), (.722, .442), (.475, .442)], r=.004)
    s.take("drl", "chin", drl, FRONT, from_front(0), "LIGHT_WHITE")
    s.sink("drl", .012, "LIGHT_WHITE", "TRIM_GLOSS")

    # --- front lid with its two outlets
    lid = outline([(-.3, -2.045), (.30, -2.03), (.445, -1.985), (.485, -1.88), (.50, -1.45), (.535, -1.02), (.575, -.79), (-.3, -.94)], r=.03)
    s.gap("paint", lid, TOP, .0045, where=from_above(.45, .3))
    panel = outline([(-.3, -2.02), (.265, -2.005), (.30, -1.95), (.36, -1.35), (.40, -.845), (-.3, -.955)], r=.012)
    s.take("lid_carbon", "paint", panel, TOP, from_above(.45, .3), "CARBON_FIBER")
    outlet = outline([(.085, -1.36), (.335, -1.385), (.325, -1.30), (.225, -1.02), (.165, -1.03), (.10, -1.28)], r=.012)
    s.take("outlet", "lid_carbon", outlet, TOP, None, "BLACK")
    s.sink("outlet", .045, "BLACK", "CARBON_FIBER")

    # --- sides
    door = outline([(-.655, .235), (-.690, .50), (-.700, .72), (-.665, .93), (-.40, 1.3), (.30, 1.3), (.405, .95), (.435, .74), (.425, .52), (.375, .345), (.31, .245)], r=.02)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .15) & (v[:, 1] < 1.21))
    wing_joint = outline([(-1.50, .72), (-1.62, .565), (-2.3, .515)], open_end=True)
    s.gap("paint", wing_joint, SIDE, .004, where=lambda v, n: (v[:, 0] > .60) & (n[:, 0] > .1) & (v[:, 1] < .70))
    tail_joint = outline([(1.50, .755), (1.66, .70), (2.4, .655)], open_end=True)
    s.gap("paint", tail_joint, SIDE, .004, where=lambda v, n: (v[:, 0] > .55) & (n[:, 0] > .1))
    sill = outline([(-.90, .05), (-.90, .182), (.88, .205), (.88, .05)])
    s.take("sill", "paint", sill, SIDE, lambda v, n: v[:, 0] > .1, "TRIM")
    intake = outline([(.655, .80), (.70, .875), (.785, .885), (.835, .83), (.850, .74), (.835, .66), (.79, .625), (.725, .655)], soft=True)
    s.take("intake_lip", "paint", intake, SIDE, right_side(.6, .1), "CARBON_FIBER")
    s.take("intake", "intake_lip", intake, SIDE, None, "BLACK", grow=-.014)
    s.sink("intake", .085, "BLACK", "BLACK")
    louvre = outline([(.60, -1.13), (.795, -1.08), (.815, -.93), (.775, -.80), (.645, -.90)], r=.012)
    s.take("louvre", "paint", louvre, TOP, lambda v, n: (v[:, 1] > .72) & (n[:, 1] > .3), "TRIM_GLOSS")
    s.sink("louvre", .028, "BLACK", "TRIM_GLOSS")
    cap = oval(.082, .082)
    s.gap("paint", lambda a, b: cap(a + .86, b - .735), SIDE, .003, where=right_side(.6, .3))

    # --- tail
    tail_dark = outline([(-.3, .335), (.40, .335), (.62, .36), (.86, .40), (.92, .30), (.90, .05), (-.3, .05)], r=.02)
    s.take("tail_dark", "paint", tail_dark, FRONT, lambda v, n: (v[:, 2] > 1.72) & (n[:, 2] > -.2), "TRIM")
    bar = outline([(-.3, .672), (.50, .672), (.72, .662), (.84, .672), (.80, .712), (.68, .728), (-.3, .720)], r=.006)
    s.take("bar", "paint", bar, FRONT, lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > 0), "TRIM_GLOSS")
    s.take("bar_light", "bar", bar, FRONT, None, "TAILLIGHT", grow=-.009)
    vent = outline([(.62, .555), (.815, .565), (.80, .46), (.66, .44)], r=.015)
    s.take("vent", "paint", vent, FRONT, lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > -.1), "MESH")
    s.sink("vent", .035, "MESH", "TRIM_GLOSS")
    engine = outline([(-.3, 1.45), (.40, 1.43), (.47, 1.47), (.50, 1.98), (.46, 2.09), (-.3, 2.13)], r=.03)
    s.gap("paint", engine, TOP, .0045, where=from_above(.6, .3))
    grille = outline([(-.3, 1.52), (.33, 1.51), (.36, 1.55), (.37, 1.84), (.34, 1.88), (-.3, 1.90)], r=.02)
    s.take("grille", "paint", grille, TOP, from_above(.6, .3), "BLACK")
    s.sink("grille", .03, "BLACK", "TRIM_GLOSS")
    return s


def fittings(field):
    """Right-hand and middle parts outside the skin. Those marked `whole` are not mirrored."""
    half, whole = [], []
    # Splitter: follows the nose in plan.
    xs = np.r_[np.linspace(-.93, .93, 41)]
    nose = -2.245 + .36 * np.clip(np.abs(xs) / .92, 0, 1.2) ** 2.6
    edge = np.column_stack([xs, nose - .055])
    whole.append(floor_plate(np.vstack([edge, [(.93, -1.70), (-.93, -1.70)]]), .118, .016, "CARBON_FIBER", .005))
    # Air blades before and behind the front wheel.
    half.append(side_plate([(-1.715, .12), (-1.655, .12), (-1.645, .30), (-1.600, .46), (-1.52, .60), (-1.56, .615), (-1.66, .50), (-1.705, .33)], .955, .012, "TRIM", .003))
    half.append(side_plate([(-.80, .13), (-.765, .13), (-.755, .52), (-.80, .555), (-.83, .53)], .945, .014, "TRIM", .003))
    # Skirt blade.
    skirt = [(.965, -.80), (.972, -.2), (.975, .55), (.955, .80), (.80, .80), (.80, -.80)]
    half.append(floor_plate([(x, z) for x, z in skirt], .125, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.60, .125), (.80, .125), (.80, .22), (.755, .235), (.66, .15)], .968, .008, "CARBON_FIBER", .002))
    # Air guides on the roof and the fins of the front outlets.
    for x, spread in ((.20, .02), (.37, .035)):
        z = np.linspace(.16, .52, 7)
        pts, _ = onto(field, np.column_stack([x + spread * np.linspace(0, 1, 7), 0 * z, z]), -2, 1.5, .5)
        lift = .020 * np.sin(np.linspace(.15, np.pi * .93, 7))
        rows = np.stack([pts - [0, .004, 0], pts + np.column_stack([0 * z, lift, 0 * z])], 1)
        half.append(sheet(rows, "TRIM_GLOSS"))
    fin = np.array([(.085, -1.29), (.115, -1.18), (.150, -1.06), (.172, -.985)])
    pts, _ = onto(field, np.column_stack([fin[:, 0], 0 * fin[:, 0], fin[:, 1]]), -2, 1.5, 1)
    high = pts + [[-.005, .006, 0], [-.012, .030, 0], [-.012, .034, 0], [0, .004, 0]]
    half.append(outward(sheet(np.stack([pts + [.018, -.03, 0], high + [.004, 0, 0], high - [.004, 0, 0], pts + [-.012, -.004, 0], pts + [.018, -.03, 0]], 1), "CARBON_FIBER", sharp=30)))
    for k in range(3):
        c = np.array([.215 + .02 * k, .712 + .012 * k, -1.32 + .075 * k])
        half.append(block((.19 - .035 * k, .004, .04), "TRIM_GLOSS", .0015, 1, c, rotation(x=-28)))
    # Slats in the wing louvre.
    for k in range(4):
        t = k / 3
        c = np.array([.700 + .012 * t, .800 - .006 * t, -1.055 + .20 * t])
        half.append(block((.165 - .03 * t, .005, .035), "TRIM_GLOSS", .0015, 1, c, rotation(x=-32, y=12)))
    # Mirror, handle, wipers.
    half += mirror_unit((.985, .985, -.505), (.215, .125, .075), (.735, .925, -.50), arm="TRIM_GLOSS")
    half += handle(field, .23, .735)
    whole += wiper(field, (-.30, -.905), (.32, -.80)) + wiper(field, (.22, -.905), (.60, -.60))
    # Tail: grille slats, duck tail, diffuser with fins, two pipes in the middle.
    half += [block((.68 / 2, .006, .034), "TRIM_GLOSS", .002, 1, (.17, .925 - .0235 * k, 1.555 + .052 * k), rotation(x=20)) for k in range(7)]
    rows = []
    for x in np.linspace(0, .78, 13):
        z = 2.245 - .30 * (x / .92) ** 2.6
        q, _ = onto(field, [[x, 0, z - .16]], -2, 1.2, .8)
        y = q[0, 1]
        s = np.clip((.80 - x) / .18, 0, 1) ** .6
        rows.append([(x, y - .006, z - .17), (x, y + .008 * s, z - .10), (x, y + .020 * s, z - .02), (x, y + .030 * s, z + .042 * s), (x, y + .022 * s, z + .046 * s), (x, y - .03, z - .012)])
    half.append(outward_strip(sheet(np.array(rows), "BODYPAINT", sharp=50)))
    for x in (.12, .27, .42, .57):
        half.append(side_plate([(1.78, .125), (2.02, .135), (2.17, .20), (2.19, .30), (1.95, .19), (1.78, .16)], x, .006, "CARBON_FIBER", .002))
    whole.append(sheet(np.array([[(x, .115, 1.70), (x, .13, 1.90), (x, .20, 2.10 - .12 * (x / .8) ** 2), (x, .335, 2.215 - .20 * (x / .8) ** 2)] for x in np.linspace(-.78, .78, 13)]), "CARBON_FIBER"))
    for x in (-.062, .062):
        whole += pipe((x, .365, 2.262), .054, .16)
    whole.append(block((.30, .16, .05), "TRIM_GLOSS", .03, 3, (0, .365, 2.195)))
    # Swan-neck wing with two elements.
    span = .93
    main = [(x, 1.300 + .012 * np.cos(x / span * np.pi / 2) - .028 * (abs(x) / span) ** 3, 2.085 + .05 * (x / span) ** 2, .245, 4 + 6 * (1 - (x / span) ** 2)) for x in np.linspace(-span, span, 15)]
    flap = [(x, y + .040 + .243 * np.sin(np.radians(a)), z + .222, .115, a + 21) for x, y, z, c, a in main]
    whole += [wing(main, "CARBON_FIBER", .10, .07), wing(flap, "CARBON_FIBER", .10, .06)]
    plate_shape = [(2.055, 1.235), (2.20, 1.205), (2.42, 1.225), (2.475, 1.30), (2.47, 1.395), (2.36, 1.385), (2.12, 1.325), (2.06, 1.30)]
    half.append(side_plate(plate_shape, span + .012, .012, "BODYPAINT", .004))
    neck = smooth_path([(1.98, .815), (2.02, .98), (1.99, 1.18), (1.985, 1.335), (2.05, 1.392), (2.16, 1.372), (2.215, 1.325)], 5)
    wide = spline([(0, .060), (.3, .036), (.6, .030), (1, .024)])(np.linspace(0, 1, len(neck)))
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half.append(side_plate(np.vstack([neck + side, (neck - side)[::-1]]), .345, .014, "TRIM_GLOSS", .004))
    # Lamp: bowl, four lights, bright ring.
    a, b, way3 = axes_of(LAMP_WAY)
    t, turn = np.linspace(0, 2 * np.pi, 48, endpoint=False), np.radians(24)
    ring = np.column_stack([.110 * np.cos(t), .142 * np.sin(t)]) @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    half.append(lamp_bowl(field, LAMP, LAMP_WAY, ring, [(1.0, .003), (.95, .020), (.72, .050), (0, .054)]))
    base = on_surface(field, [LAMP], -way3)[0]
    half += lamp_unit(base - way3 * .034, way3, .040)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = base - way3 * .040 + sx * a * .050 + sy * b * .062
            turn = np.stack([a, b, way3], 1)
            half.append(block((.040, .034, .012), "LIGHT_WHITE", .006, 2, c, turn @ rotation(z=sx * sy * 20)))
            half.append(block((.056, .050, .010), "CHROME", .010, 2, c - way3 * .006, turn @ rotation(z=sx * sy * 20)))
    return half, whole


def outward_strip(p):
    return p if (p["vertices"][:, 4]).sum() > 0 else flipped(p)


def wheels():
    """Left front and left rear wheel around their hubs, calipers apart because they do not turn."""
    from ..part import placed as put
    from ..wheel import around, barrel, caliper, centre_lock, disc, spoke, tyre
    out, still = {}, []
    for group, r, w, q, z, t, disc_r in (("LF", FR, FW, .254, FZ, FT, .204), ("LR", RR, RW, .267, RZ, RT, .195)):
        face_x = -w / 2 + .022
        parts = tyre(r, w, q, group) + [barrel(q, w, group, "RIM")]
        dish = .030 if group == "LF" else .060
        arm = spoke([(.040, .030, face_x + dish, face_x + dish + .05, .006, 0), (.075, .021, face_x + dish - .004, face_x + dish + .045, .006, 0), (.125, .017, face_x + dish - .012, face_x + dish + .034, .005, 0)], group)
        for sign in (-1, 1):
            fork = spoke([(.118, .013, face_x + dish - .011, face_x + dish + .034, .004, sign * .006), (.165, .011, face_x + dish - .022, face_x + dish + .022, .004, sign * .026), (q - .022, .010, face_x + dish * .15, face_x + .034, .004, sign * .050), (q - .004, .014, face_x - .004, face_x + .032, .004, sign * .056)], group)
            parts += around(fork, 10)
        parts += around(arm, 10)
        parts += [lathe_out([(face_x + dish - .004, .050), (face_x + dish - .010, .046), (face_x + dish - .010, .030)], "RIM", group)]
        parts += centre_lock(face_x + dish - .006, group)
        parts += disc(disc_r, -.02, group)
        out[group] = (parts, np.array([-t, r, z]))
        still += [put(caliper(disc_r, -.02, 20 if group == "LR" else 160, material="CALIPER"), (-t, r, z))]
    return out, still


def lathe_out(profile, material, group):
    p = lathe(profile, material, 24, group=group)
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3]
    return flipped(p) if np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])[:, 0].sum() > 0 else p


EYE = (-.36, 1.110, .265)
WHEEL_AT, WHEEL_TILT = (-.36, .885, -.215), 21


def cockpit(field):
    """The inside. Returns fixed parts, the steering wheel with its screen, needles and mirrors."""
    from .. import cabin as c
    screen = outline([(-.3, .925), (.35, .932), (.60, .955), (.665, .985), (.615, 1.10), (.535, 1.195), (.46, 1.222), (.25, 1.238), (-.3, 1.243)], r=.045)
    window = outline([(-.60, .935), (-.52, 1.00), (-.33, 1.115), (-.13, 1.190), (.08, 1.222), (.32, 1.222), (.58, 1.180), (.82, 1.103), (1.02, 1.010), (1.06, .975), (1.00, .955), (.60, .940), (0, .925)], r=.012)
    pillar = outline([(.40, .8), (.455, .8), (.405, 1.3), (.345, 1.3)])
    back = outline([(-.3, .60), (.36, .62), (.44, .66), (.475, .80), (.47, 1.12), (.43, 1.30), (.36, 1.345), (-.3, 1.37)], r=.03)
    windows = [
        (lambda a, b: screen(a, b) + .016, FRONT, glazing_front(.15, .85)),
        (lambda a, b: np.maximum(window(a, b), -pillar(a, b)) + .006, SIDE, glazing_side(.4, .3)),
        (lambda a, b: back(a, b) + .012, TOP, from_above(.9, .3))]
    parts = both_sides(c.shell(field, windows, (-.98, 1.30), .22, belt=.915))
    parts += c.pillar(field, [(.735, .915, -.66), (.690, 1.00, -.50), (.640, 1.09, -.33), (.585, 1.19, -.12), (.555, 1.235, .02)])
    parts += c.floor(field, (-.72, .98), .20, .79, (.105, .40))
    # Dashboard: flat top, a round-shouldered cowl over the dials, a shelf below.
    profile = [(-1.0, .885), (-.62, .930), (-.47, .925), (-.445, .900), (-.450, .850), (-.462, .785), (-.500, .765), (-.505, .690), (-.56, .640), (-1.0, .62)]
    recess = c.moved(c.box((.30, .115, .05), .012), (0.02, .846, -.440))
    nook = c.moved(c.box((.39, .20, .10), .02), (-.36, .930, -.425))
    parts.append(c.dash(field, profile, .80, [], [recess, nook], "DASH"))
    parts.append(c.cowl((-.36, .855), .215, .135, -.375, -.66))
    # Seam and trim across the front of the board.
    parts.append(block((.60, .055, .012), "CARBON_FIBER", .004, 2, (.45, .845, -.446), rotation(x=-3)))
    parts.append(block((.60, .003, .014), "STRIPE", .001, 1, (.45, .8145, -.445)))
    # Dials: rev counter in the middle, screens on both sides.
    dial_z, face_turn = -.452, rotation(x=-14)
    ring, needle = c.gauge((-.36, .905, dial_z), .056, "GAUGE", face_turn, length=.84)
    parts += ring
    parts.append(placed(block((.385, .15, .01), "TRIM_GLOSS", .004, 1), (-.36, .895, dial_z - .012), face_turn))
    lcd = placed(c.plate((0, 0, 0), .102, .062, (0, 0, 1), "DISPLAY"), (-.262, .902, dial_z), face_turn)
    parts.append(placed(c.plate((0, 0, 0), .098, .060, (0, 0, 1), "SCREEN_CAR"), (-.458, .902, dial_z), face_turn))
    parts += c.column(WHEEL_AT, WHEEL_TILT, .24)
    # Centre: screen, vents, climate keys, sport clock.
    parts.append(placed(block((.27, .098, .012), "TRIM_GLOSS", .006, 2), (.02, .848, -.446), rotation(x=-4)))
    parts.append(placed(c.plate((0, 0, .0066), .250, .086, (0, 0, 1), "SCREEN_MAP"), (.02, .848, -.446), rotation(x=-4)))
    for x in (-.075, .115):
        parts += c.vent((x, .770, -.458), (.155, .030), rotation(x=-20), 2, upright=3)
    for x in (-.62, .66):
        parts += c.vent((x, .850, -.432), (.085, .052), None, 3, upright=2)
    clock, _ = c.gauge((.02, .955, -.545), .027, "CLOCK", rotation(x=-12), needle=None)
    parts += clock
    parts.append(placed(lathe_z([(-.05, .031), (.006, .030), (.010, .028)], "TRIM"), (.02, .955, -.545), rotation(x=-12)))
    for i in range(6):
        parts += c.button((-.055 + .030 * i, .738, -.476), (.024, .010), rotation(x=-30), "SWITCH", height=.004)
    # Tunnel console with keys, lever, cup and rear lid.
    top = prism_x([(-.60, .30), (-.60, .72), (-.47, .705), (-.30, .575), (-.10, .520), (.18, .505), (.38, .500), (.42, .47), (.42, .30)], .012)
    body = c.common(top, c.prism(outline([(-.095, .2), (-.082, .74), (.082, .74), (.095, .2)], r=.01), FRONT, -.8, .6), k=.03)
    parts.append(c.console(body, (-.12, .28, -.62), (.12, .76, .45), "CONSOLE"))
    deck = rotation(x=-38)
    parts.append(placed(block((.130, .20, .006), "TRIM_GLOSS", .004, 1), (0, .644, -.383), deck))
    for row in range(3):
        for col in (-1, 1):
            parts += c.button((col * .036, .690 - .036 * row, -.4405 + .046 * row), (.050, .020), deck, "SWITCH", height=.006)
    parts += c.shifter((0, .560, -.235), "selector", 20)
    parts += [q for x, colour in ((-.038, "KNOB"), (.0, "KNOB"), (.038, "KNOB")) for q in c.knob((x, .528, -.125), .013, .016, rotation(x=-90), colour)]
    parts.append(lathe_up([(0, .040), (.004, .038), (.004, .034), (-.05, .032), (-.05, 0)], "TRIM_GLOSS", (0, .512, .02)))
    parts.append(block((.135, .030, .24), "LEATHER", .012, 3, (0, .512, .27)))
    # Seats, belts, half cage.
    for x in (-.36, .36):
        parts_seat, frame = c.seat((x, .400, .245), 21)
        parts += parts_seat + c.harness((x, .400, .245), frame, (.86, .82), "BELT")
    parts += c.cage([[(-.60, .22, .80), (-.605, .80, .80), (-.56, 1.08, .795), (-.44, 1.165, .79), (0, 1.185, .79), (.44, 1.165, .79), (.56, 1.08, .795), (.605, .80, .80), (.60, .22, .80)],
                     [(-.60, .86, .80), (0, .86, .80), (.60, .86, .80)], [(-.46, 1.13, .80), (0, .70, .81), (.58, .28, .80)], [(.46, 1.13, .80), (0, .70, .80), (-.58, .28, .80)],
                     [(-.50, 1.10, .80), (-.52, .90, 1.10), (-.53, .72, 1.32)], [(.50, 1.10, .80), (.52, .90, 1.10), (.53, .72, 1.32)]])
    parts.append(c.sheet_facing([[(x, .20, .98), (x, .62, .985), (x, .80, 1.25)] for x in np.linspace(-.72, .72, 7)], "CARPET", (0, .5, -1)))
    parts += c.extinguisher((.36, .275, -.12))
    # Doors: panel, arm rest, strap, speaker.
    for s in (-1, 1):
        skin = lambda y, z: on_surface(field, [(s * 1.1, y, z)], (-s, 0, 0), 0, .6)[0][0] - s * .03
        z = np.linspace(-.55, .36, 9)
        rows = [[(skin(.60, q) - s * .003, .615, q), (skin(.60, q) - s * .062, .600, q), (skin(.60, q) - s * .066, .575, q), (skin(.55, q) - s * .030, .535, q), (skin(.5, q) - s * .003, .50, q)] for q in z]
        parts.append(c.sheet_facing(rows, "LEATHER", (-s, .5, 0)))
        rows = [[(skin(.80, q) - s * .003, .83, q), (skin(.80, q) - s * .016, .80, q), (skin(.78, q) - s * .016, .745, q), (skin(.75, q) - s * .003, .72, q)] for q in z]
        parts.append(c.sheet_facing(rows, "CARBON_FIBER", (-s, .2, 0)))
        parts.append(c.sweep([(-.013, -.0015), (.013, -.0015), (.013, .0015), (-.013, .0015)], smooth_path([(skin(.7, q) - s * d, y, q) for q, y, d in ((-.12, .69, .006), (-.06, .672, .030), (.06, .665, .034), (.14, .68, .006))], 4), "STRIPE", up=(-s, 0, 0)))
        parts.append(placed(block((.012, .018, .085), "CHROME", .004, 2), (skin(.77, -.30) - s * .024, .772, -.30)))
        parts.append(placed(c.turned(lathe([(0, .078), (.006, .076), (.006, .066)], "TRIM_GLOSS", 28, axis=2)), (skin(.36, -.36) - s * .004, .37, -.36), rotation(y=-90 * s)))
        parts.append(placed(c.turned(lathe([(.003, .068), (.008, .03), (.010, 0)], "SPEAKER", 28, axis=2)), (skin(.36, -.36) - s * .004, .37, -.36), rotation(y=-90 * s)))
    parts += c.pedals(-.38, .335, -.74)
    # Sun visors, roof lamp, mirror.
    for s in (-1, 1):
        parts.append(placed(block((.36, .012, .13), "HEADLINER", .005, 2), (s * .30, 1.214, -.050), rotation(x=12, z=-s * 2)))
    parts.append(block((.09, .014, .07), "TRIM", .005, 2, (0, 1.212, .03)))
    body, glass = c.centre_mirror((0, 1.150, -.130), (.235, .060), (6, -14), (0, .055, -.02))
    parts += body
    wheel, _ = c.steering_wheel("round", .180, .0165, badge=(.0, .034))
    for s in (-1, 1):
        for y, kind in ((.018, "SWITCH"), (.002, "SWITCH")):
            wheel += [placed(q, (0, 0, .004)) for q in c.button((s * .088, y, 0), (.020, .011), None, kind, height=.003)]
    wheel += [placed(q, (0, 0, 0)) for q in c.knob((.052, -.062, .006), .013, .012)]
    return {"parts": parts, "wheel": wheel, "lcd": lcd, "needles": [{**needle, "kind": "rpm", "zero": -120, "step": 240 / 10000, "min": 0, "max": 10000}], "mirror": glass}


def both_sides(parts):
    from ..part import both
    return both(parts)


def prism_x(points, r=.01):
    from ..field import prism
    return prism(outline(points, r=r), SIDE, -.9, .9)


def lathe_z(profile, material):
    from ..cabin import turned
    return turned(lathe(profile, material, 28, axis=2))


def lathe_up(profile, material, at):
    p = lathe(profile, material, 28, axis=1)
    v, f = p["vertices"], p["faces"]
    k = v[f][:, :, :3]
    return placed(p if np.cross(k[:, 1] - k[:, 0], k[:, 2] - k[:, 0])[:, 1].sum() > 0 else flipped(p), at)


NAME, KEY, SOUND = "Norden RS", "norden-rs", "flat6"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 13.3
PICTURES = {
    "tread": "semi", "tyre": ("VARGO", "275/35 R20  335/30 R21"), "ceramic": True,
    "gauge": textures.dial(10000, 1000, 250, 9000, "1/min x 1000", digits=1000, face=(232, 184, 20), ink=(18, 18, 18), name="RS"),
    "badge": textures.badge("NORDEN", "N"), "script": textures.script("NORDEN RS"),
}
LOOK = {"BODYPAINT": ((.78, .79, .80), .05, .22), "RIM": ((.42, .27, .07), .85, .30)}

PHYSICS = {
    "radius": .3585, "front_radius": FR, "rear_radius": RR, "front_z": FZ, "rear_z": RZ, "front_half_track": FT, "rear_half_track": RT, "front_width": FW, "rear_width": RW,
    "front_wheel_inertia": 1.25, "rear_wheel_inertia": 1.6, "rest": .32, "droop": .11, "mass": 1530, "cg": [0, 0, .246], "body_inertia": [1880, 2010, 520], "collision_size": [1.86, .6, 4.5], "floor_offset": .4,
    "spring": [88000, 88000, 120000, 120000], "damper": [6400, 6400, 8200, 8200], "arb": [46000, 30000], "static_camber": [-2.6, -2.0], "camber_gain": [-20, -16], "roll_center": [.04, .08], "torsional_stiffness": 34000, "unsprung_mass": [34, 40],
    "gears": [3.75, 2.38, 1.72, 1.34, 1.11, .96, .84], "final_drive": 4.55, "efficiency": .93, "upshift_time": .05, "downshift_time": .06, "engine_inertia": .11, "idle_rpm": 950, "redline_rpm": 9000,
    "rpm_points": [900, 2000, 3000, 4000, 5000, 6300, 7500, 8500, 9000, 9400], "torque_points": [230, 310, 362, 400, 442, 465, 456, 433, 408, 330], "coast_rpm": 9000, "clutch_capacity": 760,
    "engine_friction_nm": 0, "engine_viscous": 0, "engine_pumping_nm": 46, "drive": "RWD", "diff_power": .42, "diff_coast": .50, "diff_preload": 70,
    "brake_total": 15200, "brake_front": .60, "asphalt_mu": 1.42, "curb_mu": 1.08, "load_sensitivity": .11, "reference_load": 3900, "front_lat_grip": 1.02, "rear_lat_grip": 1.09, "rear_long_grip": 1.14, "axle_peak_slip": [.115, .108], "axle_slide": [.92, .925], "peak_slip_ratio": .11, "front_relaxation": .22, "rear_relaxation": .24,
    "steering_lock_deg": 34, "aero_model": "BODY", "drs_enabled": True, "aero_body_area": .86, "aero_drag": 1.0, "aero_front_area": .72, "aero_rear_area": 1.50, "aero_side_area": 1.7,
}
set_cg(PHYSICS, .455)

EMBLEMS = [("BADGE_DECAL", (0, .60, -2.02), (0, .9, -.45), .062, 0), ("SCRIPT_DECAL", (0, .645, 2.25), (0, .1, 1), .34, 0)]

SPONSORS = [
    ("windscreen", "sun strip across the top of the windscreen", "8:1", [((0, 1.19, -.27), (0, .55, -.85), .86, 0)]),
    ("lid-top", "front lid, upper middle", "4:1", [((0, .80, -1.12), (0, 1, -.2), .22, 0)]),
    ("lid-middle", "front lid, large middle field", "4:1", [((0, .72, -1.56), (0, 1, -.2), .54, 0)]),
    ("lid-nose", "nose above the grille", "8:1", [((0, .52, -2.20), (0, .6, -.8), .50, 0)]),
    ("nose-side", "nose below the lamps, both sides", "4:1", [((.62, .515, -2.10), (.35, .25, -.9), .24, 0)], "both"),
    ("grille", "small plate in the grille", "4:1", [((0, .30, -2.22), (0, 0, -1), .20, 0)]),
    ("lamp-side", "front wing behind the lamp, both sides", "4:1", [((.72, .72, -1.62), (.45, .85, -.2), .22, 0)], "both"),
    ("wing-front", "front wing above the wheel, both sides", "1:1", [((.80, .80, -1.23), (.62, .78, 0), .15, 0)], "both"),
    ("wing-back", "behind the front wheel, upper field, both sides", "4:1", [((.88, .62, -.63), (1, .1, 0), .20, 0)], "both"),
    ("wing-low", "behind the front wheel, lower field, both sides", "4:1", [((.88, .53, -.63), (1, 0, 0), .20, 0)], "both"),
    ("door-number", "door, start number field, both sides", "1:1", [((.88, .58, -.36), (1, 0, 0), .27, 0)], "both"),
    ("door-large", "door, large field, both sides", "4:1", [((.88, .60, .07), (1, 0, 0), .54, 0)], "both"),
    ("door-low", "door, lower edge, both sides", "8:1", [((.88, .37, -.12), (1, 0, 0), .74, 0)], "both"),
    ("door-top", "door, below the window, both sides", "8:1", [((.86, .845, -.12), (1, .35, 0), .44, 0)], "both"),
    ("skirt", "side skirt, both sides", "8:1", [((.90, .155, .0), (1, 0, 0), .46, 0)], "both"),
    ("side-window", "rear side window, both sides", "4:1", [((.70, 1.04, .67), (1, .5, .1), .24, -8)], "both"),
    ("roof", "roof", "4:1", [((0, 1.28, .22), (0, 1, 0), .30, 0)]),
    ("roof-edge", "above the side window, both sides", "8:1", [((.585, 1.235, .15), (.8, .75, 0), .42, 0)], "both"),
    ("haunch", "rear wing before the wheel, both sides", "1:1", [((.92, .48, .72), (1, 0, 0), .17, 0)], "both"),
    ("haunch-top", "rear wing above the wheel, both sides", "4:1", [((.90, .86, 1.24), (.75, .65, 0), .40, 0)], "both"),
    ("haunch-back", "rear wing behind the wheel, both sides", "4:1", [((.90, .62, 1.86), (1, .1, .35), .25, 0)], "both"),
    ("rear-window", "top edge of the rear window", "8:1", [((0, 1.16, .98), (0, .92, .38), .60, 0)]),
    ("engine-lid", "engine lid below the grille", "4:1", [((0, .84, 2.00), (0, .95, .3), .26, 0)]),
    ("tail", "middle of the tail", "8:1", [((0, .575, 2.24), (0, 0, 1), .62, 0)]),
    ("tail-side", "tail, outside, both sides", "4:1", [((.62, .60, 2.15), (.3, 0, .95), .22, 0)], "both"),
    ("plate", "number plate field", "4:1", [((0, .485, 2.24), (0, -.1, 1), .44, 0)]),
    ("wing-main", "rear wing, upper side", "4:1", [((0, 1.31, 2.20), (0, 1, -.12), .60, 0)]),
    ("wing-under", "rear wing flap, seen from behind", "8:1", [((0, 1.38, 2.37), (0, -.86, .5), .78, 0)]),
    ("endplate", "end plates of the rear wing, both sides", "4:1", [((.94, 1.30, 2.27), (1, 0, 0), .30, 0)], "both"),
    ("mirror", "door mirrors, both sides", "4:1", [((.985, .985, -.56), (0, .1, -1), .13, 0)], "both"),
]
