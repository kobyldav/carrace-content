"""Norden RS: a rear-engined road racer with a flat six and a big wing. Our own design in the style of its class."""
import numpy as np

from ..body import FRONT, SIDE, TOP, Skin, from_above, from_behind, from_front, glazing_front, glazing_side, onto, outline, right_side
from ..field import Loft, arch, crest, cut, dressed, cylinder, face, mirror, smax, smin, oval, spline, view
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
    zs = [-2.32, -2.08, -1.75, -1.46, -1.23, -.90, -.60, -.10, .40, .80, 1.23, 1.60, 1.95, 2.40]

    def along(xs, ys):
        return list(zip(zs, np.broadcast_to(xs, len(zs)), np.broadcast_to(ys, len(zs))))

    lower = Loft([
        along(0, .11),
        along([.70, .78, .82, .82, .82, .82, .82, .82, .82, .82, .82, .82, .80, .74], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .11, .14, .20, .30]),
        along([.86, .90, .928, .935, .938, .925, .915, .915, .92, .93, .95, .945, .92, .84], [.17, .17, .17, .17, .17, .17, .17, .17, .17, .18, .19, .22, .28, .36]),
        along([.86, .905, .932, .940, .944, .925, .908, .902, .912, .935, .960, .955, .925, .84], [.34, .34, .35, .36, .37, .37, .37, .37, .38, .39, .40, .42, .45, .49]),
        along([.83, .89, .926, .938, .942, .930, .912, .906, .916, .938, .962, .955, .92, .83], [.44, .47, .51, .54, .56, .56, .56, .56, .57, .58, .60, .60, .60, .60]),
        along([.76, .835, .888, .910, .918, .915, .905, .902, .910, .928, .948, .938, .895, .80], [.49, .54, .625, .69, .725, .735, .735, .735, .74, .76, .775, .765, .73, .68]),
        along([.67, .735, .800, .835, .850, .860, .862, .866, .866, .870, .880, .862, .815, .74], [.51, .57, .685, .770, .815, .828, .828, .828, .85, .875, .885, .865, .815, .745]),
        along([.57, .625, .690, .715, .725, .745, .775, .790, .775, .76, .755, .735, .69, .62], [.52, .58, .705, .800, .852, .870, .872, .885, .91, .935, .935, .905, .85, .775]),
        along([.42, .46, .500, .520, .530, .550, .570, .58, .58, .58, .56, .54, .50, .46], [.522, .575, .690, .780, .828, .862, .872, .89, .92, .945, .955, .925, .87, .79]),
        along([.22, .24, .255, .265, .270, .280, .290, .30, .30, .30, .29, .28, .26, .24], [.525, .575, .690, .775, .820, .858, .875, .89, .92, .95, .965, .94, .885, .80]),
        along(0, [.526, .578, .692, .775, .820, .858, .875, .89, .92, .95, .968, .945, .89, .805]),
    ], tight=[0, .5, .5, 0, 0, 0, 0, 0, 0, 0, 0], fair=.06)
    zf = spline([(.05, -2.17), (.10, -2.215), (.2, -2.24), (.35, -2.248), (.42, -2.235), (.48, -2.20), (.54, -2.13), (.62, -2.02), (.75, -1.8), (.9, -1.6)])
    zr = spline([(.1, 1.98), (.2, 2.08), (.32, 2.17), (.45, 2.225), (.58, 2.24), (.68, 2.25), (.755, 2.265), (.82, 2.24), (.95, 2.1)])
    front = face(lambda x, y: zf(y) + .34 * np.clip(np.abs(x) / .92, 0, 1.2) ** 2.7, -1, .35)
    rear = face(lambda x, y: zr(y) - .44 * np.clip(np.abs(x) / .92, 0, 1.2) ** 2.5, 1, .3)

    def bend(p):
        x, z = np.abs(p[:, 0]), p[:, 2]
        w = np.clip((.15 - z) / .5, 0, 1)
        r = np.clip((z - .5) / .8, 0, 1)
        return z - w * w * (3 - 2 * w) * .42 * x ** 2 + r * r * (3 - 2 * r) * .22 * x ** 2

    top = spline([(-1.20, .66), (-.97, .805), (-.65, 1.045), (-.42, 1.203), (-.18, 1.275), (.12, 1.300), (.42, 1.291), (.78, 1.236), (1.15, 1.130), (1.55, .995), (2.0, .845), (2.3, .75)])
    zc = [-1.20, -.97, -.65, -.42, -.18, .12, .42, .78, 1.15, 1.55, 2.3]

    def line(xs, down):
        return [(z, x, top(z) - d) for z, x, d in zip(zc, xs, down)]

    cabin = Loft([
        [(-1.20, 0, .5), (2.3, 0, .5)],
        [(-1.20, .80, .5), (.5, .82, .5), (1.2, .76, .5), (2.3, .58, .5)],
        list(zip(zc, [.80, .797, .795, .793, .792, .792, .790, .782, .755, .70, .54], [.62, .775, .855, .885, .905, .925, .94, .955, .94, .87, .70])),
        list(zip(zc, [.76, .765, .755, .742, .732, .728, .728, .728, .712, .655, .50], [.64, .785, .945, 1.03, 1.07, 1.085, 1.085, 1.06, 1.0, .905, .72])),
        line([.715, .72, .690, .660, .638, .628, .628, .632, .630, .59, .44], [.012, .016, .040, .060, .070, .074, .074, .070, .060, .045, .02]),
        line([.56, .56, .535, .505, .480, .470, .470, .478, .48, .45, .34], [.005, .007, .015, .022, .026, .028, .028, .026, .022, .016, .008]),
        line([.30] * 10 + [.2], [.001, .002, .004, .006, .007, .008, .008, .007, .006, .004, .002]),
        line([0] * 11, [0] * 11),
    ], bend=bend, tight=[0, 0, 0, 0, .12, 0, 0, 0], fair=.045)

    def body(p):
        d = smax(smax(lower(p), front(p), .09), rear(p), .05)
        return smin(d, cabin(p), .035)

    # Lips round the wheel openings, the blade in the door behind the front wheel.
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .74) / .1, 0, 1) * np.clip((.90 - p[:, 1]) / .1, 0, 1)
    skin = dressed(body, arch(FZ, FR, .395, .016, .060, flank), arch(RZ, RR, .41, .016, .060, flank),
                   crest([(-.86, .60), (-.55, .640), (-.05, .672), (.30, .690)], SIDE, .013, .16, .035, flank, .25),
                   # The front wings stand up as long ridges beside the bonnet, the haunch as a soft fold.
                   crest([(.60, -1.55), (.635, -1.30), (.655, -1.05), (.665, -.85)], TOP, .013, .16, .06, lambda p: (p[:, 1] > .6) * 1.0),
                   crest([(.45, .790), (.85, .845), (1.23, .868), (1.65, .835)], SIDE, .012, .15, .06, lambda p: np.clip((np.abs(p[:, 0]) - .70) / .1, 0, 1)))
    arches = [cylinder((.98, FR, FZ), .378, .42), cylinder((1.0, RR, RZ), .392, .44)]
    return mirror(cut(skin, *arches, k=.008))


LAMP = (.712, .690, -1.715)
LAMP_WAY = (.42, .62, -.72)
SCREEN = [(-.3, .800), (.30, .806), (.60, .832), (.745, .862), (.700, .955), (.640, 1.075), (.585, 1.190), (.545, 1.208), (.30, 1.226), (-.3, 1.232)]
WINDOW = [(-.655, .885), (-.57, .955), (-.42, 1.055), (-.25, 1.135), (-.05, 1.188), (.15, 1.210), (.36, 1.206), (.60, 1.165), (.82, 1.100), (.97, 1.040), (1.015, 1.005), (.985, .985), (.70, .950), (.10, .915)]


def bodywork(cell=.006):
    """The outer skin, cut into panels, glass, lamps and inlets. Right half."""
    field = shape()
    s = Skin(field, (0, .02, -2.5), (1.08, 1.4, 2.45), cell)
    # Wheel houses: the inside of the openings is dark plastic.
    for z, r, cut_r in ((FZ, FR, .378), (RZ, RR, .392)):
        s.take_value("house%d" % (z > 0), "paint", np.hypot(s.parts["paint"]["vertices"][:, 2] - z, s.parts["paint"]["vertices"][:, 1] - r) - cut_r - .0035, None, "LINER")

    # --- glass
    screen = outline(SCREEN, r=.02)
    ahead = glazing_front(.15, .85)
    s.take("frit", "paint", screen, FRONT, ahead, "TRIM_GLOSS")
    s.take("screen", "frit", screen, FRONT, None, "GLASS_FRONT", grow=-.026)
    window = outline(WINDOW, r=.02)
    s.take("side", "paint", window, SIDE, glazing_side(.4, .3), "TRIM_GLOSS")
    pillar = outline([(.40, .8), (.455, .8), (.405, 1.3), (.345, 1.3)])
    door_glass = lambda a, b: np.maximum(window(a, b), -pillar(a, b))
    s.take("side_glass", "side", door_glass, SIDE, None, "GLASS_SIDE", grow=-.016)
    back = outline([(-.3, .60), (.38, .62), (.455, .68), (.485, .85), (.475, 1.485), (-.3, 1.50)], r=.02)
    s.take("back", "paint", back, TOP, from_above(.9, .3), "TRIM_GLOSS")
    s.take("back_glass", "back", back, TOP, None, "GLASS_REAR", grow=-.022)

    # --- lamps
    lamp = oval(.136, .166, 2.1, 26)
    face_of = lambda name: s.parts[name]["vertices"]
    near = lambda v, n: (np.linalg.norm(v - np.array(LAMP), axis=1) < .26) & (n @ (np.array(LAMP_WAY) / np.linalg.norm(LAMP_WAY)) > .2)
    s.take_value("lamp_ring", "paint", view(LAMP, LAMP_WAY, lamp)(face_of("paint")), near, "TRIM_GLOSS")
    s.take_value("lamp_glass", "lamp_ring", view(LAMP, LAMP_WAY, lamp)(face_of("lamp_ring")) + .008, None, "LENS")

    # --- nose
    dark = outline([(-.3, .345), (.36, .356), (.385, .398), (.68, .418), (.745, .408), (.835, .165), (.83, .05), (-.3, .05)], r=.012)
    s.take("chin", "paint", dark, FRONT, lambda v, n: (v[:, 2] < -1.70) & (n[:, 2] < .1), "TRIM")
    mouth = outline([(-.3, .322), (.50, .336), (.555, .315), (.545, .205), (.50, .186), (-.3, .180)], r=.02)
    s.take("mouth", "chin", mouth, FRONT, from_front(), "MESH")
    s.sink("mouth", .055, "MESH", "TRIM_GLOSS")
    cheek = outline([(.60, .350), (.695, .350), (.755, .205), (.615, .200)], r=.015)
    s.take("cheek", "chin", cheek, FRONT, from_front(0), "MESH")
    s.sink("cheek", .05, "MESH", "TRIM_GLOSS")
    drl = outline([(.400, .372), (.685, .386), (.675, .408), (.405, .395)], r=.004)
    s.take("drl", "chin", drl, FRONT, from_front(0), "LIGHT_WHITE")
    s.sink("drl", .012, "LIGHT_WHITE", "TRIM_GLOSS")

    # --- front lid with its two outlets
    lid = outline([(-.3, -2.105), (.35, -2.095), (.42, -2.03), (.46, -1.80), (.515, -1.45), (.555, -1.10), (.60, -.89), (-.3, -1.02)], r=.03)
    s.gap("paint", lid, TOP, .0045, where=from_above(.45, .3))
    outlet = outline([(.100, -1.885), (.350, -1.850), (.345, -1.62), (.160, -1.46), (.130, -1.47)], r=.012)
    s.take("outlet", "paint", outlet, TOP, from_above(.45, .3), "BLACK")
    s.sink("outlet", .045, "BLACK", "TRIM_GLOSS")

    # --- sides
    door = outline([(-.655, .235), (-.690, .50), (-.700, .72), (-.665, .93), (-.40, 1.3), (.30, 1.3), (.405, .95), (.435, .74), (.425, .52), (.375, .345), (.31, .245)], r=.02)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .15) & (v[:, 1] < 1.21))
    wing_joint = outline([(-1.50, .72), (-1.62, .565), (-2.3, .515)], open_end=True)
    s.gap("paint", wing_joint, SIDE, .004, where=lambda v, n: (v[:, 0] > .60) & (n[:, 0] > .1) & (v[:, 1] < .70))
    tail_joint = outline([(1.50, .755), (1.66, .70), (2.4, .655)], open_end=True)
    s.gap("paint", tail_joint, SIDE, .004, where=lambda v, n: (v[:, 0] > .55) & (n[:, 0] > .1))
    sill = outline([(-.90, .05), (-.90, .182), (.88, .205), (.88, .05)])
    s.take("sill", "paint", sill, SIDE, lambda v, n: v[:, 0] > .1, "TRIM")
    intake = outline([(.655, .800), (.735, .848), (.825, .845), (.872, .785), (.845, .690), (.775, .605), (.690, .585)], r=.03)
    s.take("intake", "paint", intake, SIDE, right_side(.6, .1), "BLACK", grow=-.018)
    s.sink("intake", .085, "BLACK", "TRIM_GLOSS")
    louvre = outline([(-1.385, .845), (-1.246, .880), (-1.09, .850), (-1.0, .765), (-.905, .650), (-.97, .662), (-1.08, .742), (-1.215, .755), (-1.310, .752)], r=.012)
    s.take("louvre", "paint", louvre, SIDE, lambda v, n: (v[:, 0] > .70) & (n[:, 0] > .1), "TRIM_GLOSS")
    s.sink("louvre", .022, "TRIM_GLOSS", "TRIM_GLOSS")

    # --- bare carbon on bonnet and roof, a pinstripe along the doors
    s.take("bonnet", "paint", outline([(-.3, -1.985), (.300, -1.975), (.372, -1.80), (.445, -1.30), (.515, -.955), (-.3, -1.050)], r=.03), TOP, from_above(.45, .3), "CARBON_FIBER")
    s.take("roof", "paint", outline([(-.3, -.40), (.430, -.38), (.455, 0), (.455, .45), (.44, .72), (-.3, .74)], r=.03), TOP, lambda v, n: (v[:, 1] > 1.13) & (n[:, 1] > .5), "CARBON_FIBER")
    low = right_side(.6, .1)
    s.take("side_line", "paint", outline([(-.62, .255), (.72, .262), (.735, .290), (-.62, .272)], r=.002), SIDE, low, "STRIPE")
    s.take("rear_low", "paint", outline([(1.58, .04), (1.60, .165), (1.75, .215), (2.4, .40), (2.4, .04)], r=.01), SIDE, lambda v, n: (n[:, 1] < .2) & (v[:, 2] > 1.5), "TRIM")

    # --- tail
    tail_dark = outline([(-.3, .470), (.56, .470), (.72, .465), (.785, .42), (.80, .31), (.95, .25), (1.05, .05), (-.3, .05)], r=.012)
    s.take("tail_dark", "paint", tail_dark, FRONT, lambda v, n: (v[:, 2] > 1.72) & (n[:, 2] > -.2), "TRIM")
    plate = outline([(-.3, .440), (.30, .440), (.30, .315), (-.3, .315)], r=.01)
    s.take("plate", "tail_dark", plate, FRONT, from_behind(), "TRIM_GLOSS")
    s.sink("plate", .02, "TRIM_GLOSS", "TRIM")
    vent = outline([(.53, .435), (.735, .430), (.755, .335), (.56, .335)], r=.012)
    s.take("vent", "tail_dark", vent, FRONT, from_behind(-.1), "MESH")
    s.sink("vent", .035, "MESH", "TRIM_GLOSS")
    bar = outline([(-.3, .682), (.47, .684), (.53, .648), (.78, .690), (.865, .765), (.855, .790), (.66, .742), (.48, .716), (-.3, .712)], r=.006)
    s.take("bar", "paint", bar, FRONT, lambda v, n: (v[:, 2] > 1.65) & (n[:, 2] > 0), "TRIM_GLOSS")
    strip = outline([(-.3, .690), (.50, .692), (.66, .716), (.845, .768), (.840, .779), (.66, .731), (.49, .707), (-.3, .704)], r=.002)
    s.take("bar_light", "bar", strip, FRONT, None, "TAILLIGHT")
    engine = outline([(-.3, 1.40), (.50, 1.40), (.545, 1.70), (.60, 2.02), (.55, 2.10), (-.3, 2.16)], r=.03)
    s.gap("paint", engine, TOP, .0045, where=from_above(.6, .3))
    grille = outline([(-.3, 1.53), (.44, 1.515), (.45, 1.55), (.435, 1.94), (.40, 1.97), (-.3, 1.985)], r=.015)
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
    half.append(side_plate([(-1.775, .13), (-1.675, .13), (-1.665, .30), (-1.615, .44), (-1.53, .575), (-1.565, .58), (-1.685, .485), (-1.755, .33)], .955, .012, "TRIM", .003))
    half.append(side_plate([(-.835, .13), (-.735, .13), (-.800, .525), (-.880, .535), (-.895, .51)], .945, .014, "TRIM", .003))
    half.append(side_plate([(1.655, .14), (1.76, .16), (1.78, .30), (1.745, .47), (1.66, .56), (1.625, .54), (1.665, .42), (1.68, .28)], .945, .014, "TRIM", .003))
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
    fin = np.array([(.104, -1.86), (.112, -1.72), (.126, -1.58), (.146, -1.465)])
    pts, _ = onto(field, np.column_stack([fin[:, 0], 0 * fin[:, 0], fin[:, 1]]), -2, 1.5, 1)
    high = pts + [[-.005, .006, 0], [-.012, .030, 0], [-.012, .034, 0], [0, .004, 0]]
    half.append(outward(sheet(np.stack([pts + [.018, -.03, 0], high + [.004, 0, 0], high - [.004, 0, 0], pts + [-.012, -.004, 0], pts + [.018, -.03, 0]], 1), "CARBON_FIBER", sharp=30)))
    for k in range(3):
        c = onto(field, [[.235 - .012 * k, 0, -1.78 + .075 * k]], -2, 1.5, 1)[0][0] - [0, .014, 0]
        half.append(block((.21 - .035 * k, .004, .045), "TRIM_GLOSS", .0015, 1, c, rotation(x=-30)))
    # Mirror, handle, wipers.
    half += mirror_unit((.975, .955, -.395), (.235, .125, .085), (.785, .880, -.44), shell="CARBON_FIBER", arm="TRIM_GLOSS")
    half += handle(field, .255, .735, length=.22)
    whole += wiper(field, (-.30, -.905), (.32, -.80)) + wiper(field, (.22, -.905), (.60, -.60))
    # Tail: grille slats, duck tail, diffuser with fins, two pipes in the middle.
    half += [block((.86 / 2, .006, .036), "TRIM_GLOSS", .002, 1, onto(field, [[.215, 0, 1.56 + .058 * k]], -2, 1.5, 1)[0][0] - [0, .012, 0], rotation(x=22)) for k in range(7)]
    rows = []
    for x in np.r_[np.linspace(0, .66, 11), .69, .71, .72]:
        z = 2.235 - .44 * (x / .92) ** 2.5
        q, _ = onto(field, [[x, 0, z - .16]], -2, 1.2, .8)
        y = q[0, 1]
        s = np.clip((.72 - x) / .16, 0, 1) ** .6
        rows.append([(x, y - .006, z - .17), (x, y + .012 * s, z - .11), (x, y + .034 * s, z - .05), (x, y + .058 * s, z + .012 * s), (x, y + .048 * s, z + .018 * s), (x, y - .03, z - .012)])
    half.append(outward_strip(sheet(np.array(rows), "BODYPAINT", sharp=50)))
    for x in (.12, .27, .42, .57):
        half.append(side_plate([(1.78, .125), (2.02, .135), (2.17, .20), (2.19, .30), (1.95, .19), (1.78, .16)], x, .006, "CARBON_FIBER", .002))
    whole.append(sheet(np.array([[(x, .115, 1.70), (x, .13, 1.90), (x, .20, 2.10 - .12 * (x / .8) ** 2), (x, .325, 2.190 - .24 * (x / .8) ** 2)] for x in np.linspace(-.73, .73, 13)]), "CARBON_FIBER"))
    for x in (-.062, .062):
        whole += pipe((x, .238, 2.215), .050, .20)
    whole.append(block((.25, .13, .05), "TRIM_GLOSS", .03, 3, (0, .238, 2.13)))
    # Swan-neck wing with two elements.
    span = .93
    main = [(x, 1.262 + .010 * np.cos(x / span * np.pi / 2) - .012 * (abs(x) / span) ** 3, 1.755 + .02 * (x / span) ** 2, .245, 5 + 4 * (1 - (x / span) ** 2)) for x in np.linspace(-span, span, 15)]
    flap = [(x, y + .040 + .243 * np.sin(np.radians(a)), z + .222, .115, a + 21) for x, y, z, c, a in main]
    whole += [wing(main, "CARBON_FIBER", .10, .07), wing(flap, "CARBON_FIBER", .10, .06)]
    plate_shape = [(1.665, 1.185), (1.83, 1.180), (1.96, 1.210), (2.105, 1.305), (2.12, 1.385), (1.92, 1.388), (1.775, 1.355), (1.695, 1.275)]
    half.append(side_plate(plate_shape, span + .012, .012, "BODYPAINT", .004))
    neck = smooth_path([(1.655, .940), (1.70, 1.10), (1.745, 1.27), (1.80, 1.375), (1.90, 1.415), (2.01, 1.405), (2.06, 1.365)], 5)
    wide = spline([(0, .060), (.3, .036), (.6, .030), (1, .024)])(np.linspace(0, 1, len(neck)))
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half.append(side_plate(np.vstack([neck + side, (neck - side)[::-1]]), .345, .014, "TRIM_GLOSS", .004))
    # Lamp: bowl, four lights, bright ring.
    a, b, way3 = axes_of(LAMP_WAY)
    t, turn = np.linspace(0, 2 * np.pi, 48, endpoint=False), np.radians(26)
    ring = np.column_stack([.129 * np.cos(t), .159 * np.sin(t)]) @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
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
        parts = tyre(r, w, q, group) + barrel(q, w, group, "RIM")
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


EYE = (-.36, 1.085, .285)
WHEEL_AT, WHEEL_TILT = (-.36, .885, -.215), 21


def cockpit(field):
    """The inside. Returns fixed parts, the steering wheel with its screen, needles and mirrors."""
    from .. import cabin as c
    screen = outline(SCREEN, r=.02)
    window = outline(WINDOW, r=.02)
    pillar = outline([(.40, .8), (.455, .8), (.405, 1.3), (.345, 1.3)])
    back = outline([(-.3, .60), (.36, .62), (.44, .66), (.475, .80), (.47, 1.12), (.43, 1.30), (.36, 1.345), (-.3, 1.37)], r=.03)
    windows = [
        (lambda a, b: screen(a, b) + .016, FRONT, glazing_front(.15, .85)),
        (lambda a, b: np.maximum(window(a, b), -pillar(a, b)) + .006, SIDE, glazing_side(.4, .3)),
        (lambda a, b: back(a, b) + .012, TOP, from_above(.9, .3))]
    parts = both_sides(c.shell(field, windows, (-.98, 1.30), .22, belt=.915))
    parts += c.pillar(field, [(.765, .875, -.70), (.725, .97, -.56), (.675, 1.075, -.41), (.615, 1.170, -.26), (.585, 1.210, -.12)])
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
LOOK = {"BODYPAINT": ((.78, .79, .80), .05, .22), "STRIPE": ((.62, .012, .015), 0, .5), "RIM": ((.42, .27, .07), .85, .30)}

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
    ("lid-top", "front lid, upper middle", "4:1", [((0, .84, -1.17), (0, 1, -.2), .34, 0)]),
    ("lid-middle", "front lid, large middle field", "4:1", [((0, .71, -1.99), (0, 1, -.35), .44, 0)]),
    ("lid-nose", "nose above the grille", "8:1", [((0, .52, -2.20), (0, .6, -.8), .50, 0)]),
    ("nose-side", "nose below the lamps, both sides", "4:1", [((.62, .515, -2.10), (.35, .25, -.9), .24, 0)], "both"),
    ("grille", "small plate in the grille", "4:1", [((0, .30, -2.22), (0, 0, -1), .20, 0)]),
    ("lamp-side", "front wing behind the lamp, both sides", "4:1", [((.80, .80, -1.47), (.45, .85, -.2), .17, 0)], "both"),
    ("wing-front", "front wing above the wheel, both sides", "1:1", [((.89, .60, -1.63), (.9, .2, -.2), .10, 0)], "both"),
    ("wing-back", "behind the front wheel, upper field, both sides", "4:1", [((.88, .60, -.66), (1, .1, 0), .17, 0)], "both"),
    ("wing-low", "behind the front wheel, lower field, both sides", "4:1", [((.88, .35, -.62), (1, 0, 0), .15, 0)], "both"),
    ("door-number", "door, start number field, both sides", "1:1", [((.88, .530, -.36), (1, 0, 0), .22, 0)], "both"),
    ("door-large", "door, large field, both sides", "4:1", [((.88, .575, .07), (1, 0, 0), .54, 0)], "both"),
    ("door-low", "door, lower edge, both sides", "8:1", [((.88, .37, -.12), (1, 0, 0), .74, 0)], "both"),
    ("door-top", "door, below the window, both sides", "8:1", [((.86, .845, -.12), (1, .35, 0), .44, 0)], "both"),
    ("skirt", "side skirt, both sides", "8:1", [((.90, .155, .0), (1, 0, 0), .46, 0)], "both"),
    ("side-window", "rear side window, both sides", "4:1", [((.70, 1.055, .69), (1, .5, .1), .22, -10)], "both"),
    ("roof", "roof", "4:1", [((0, 1.28, .22), (0, 1, 0), .30, 0)]),
    ("roof-edge", "above the side window, both sides", "8:1", [((.585, 1.235, .15), (.8, .75, 0), .42, 0)], "both"),
    ("haunch", "rear wing before the wheel, both sides", "1:1", [((.92, .48, .72), (1, 0, 0), .17, 0)], "both"),
    ("haunch-top", "rear wing above the wheel, both sides", "4:1", [((.90, .86, 1.24), (.75, .65, 0), .40, 0)], "both"),
    ("haunch-back", "rear wing behind the wheel, both sides", "4:1", [((.90, .62, 1.86), (1, .1, .35), .25, 0)], "both"),
    ("rear-window", "top edge of the rear window", "8:1", [((0, 1.16, .98), (0, .92, .38), .60, 0)]),
    ("engine-lid", "engine lid below the grille", "4:1", [((0, .84, 2.07), (0, .95, .3), .26, 0)]),
    ("tail", "middle of the tail", "8:1", [((0, .575, 2.24), (0, 0, 1), .62, 0)]),
    ("tail-side", "tail, outside, both sides", "4:1", [((.64, .565, 2.05), (.45, 0, .9), .20, 0)], "both"),
    ("plate", "number plate field", "4:1", [((0, .378, 2.24), (0, -.05, 1), .42, 0)]),
    ("wing-main", "rear wing, upper side", "4:1", [((0, 1.28, 1.86), (0, 1, -.12), .60, 0)]),
    ("wing-under", "rear wing flap, seen from behind", "8:1", [((0, 1.36, 2.05), (0, -.80, .6), .78, 0)]),
    ("endplate", "end plates of the rear wing, both sides", "4:1", [((.94, 1.29, 1.90), (1, 0, 0), .26, 0)], "both"),
    ("mirror", "door mirrors, both sides", "4:1", [((.975, .955, -.46), (0, .1, -1), .13, 0)], "both"),
]
