"""Lavena D4 Rally: square five-door hatchback with swollen arches, four-wheel drive and a turbocharged four. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Lavena D4 Rally", "lavena-d4-rally", "fourturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 16.0
FZ, RZ = -1.24, 1.24
FR = RR = .2955
FT, RT = .759, .751
FW, RW = .205, .205
WHEELS = ((FZ, FR, .322, .97), (RZ, RR, .324, .96))

SCREEN = outline([(-.4, .888), (.45, .882), (.660, .866), (.694, .876), (.668, .935), (.600, 1.070), (.540, 1.195), (.512, 1.250), (.478, 1.276), (-.4, 1.292)], r=.014)
WINDOW = outline([(-.765, .838), (-.60, 1.010), (-.44, 1.155), (-.365, 1.222), (-.29, 1.246), (.20, 1.262), (.70, 1.262), (.795, 1.245), (.98, 1.060), (1.180, .868), (1.160, .856), (.40, .846)], r=.012)
PILLARS = [outline([(.172, .78), (.290, .78), (.260, 1.35), (.142, 1.35)]), outline([(.968, .78), (.992, .78), (.758, 1.35), (.734, 1.35)])]
SCREEN_BACK, SCREEN_LOW = .15, .858
REAR = outline([(-.4, .930), (.50, .935), (.585, .955), (.560, 1.080), (.520, 1.200), (.49, 1.225), (-.4, 1.240)], r=.03)


def shape():
    z = [-2.30, -2.05, -1.85, -1.62, -1.24, -.90, -.45, .10, .50, .90, 1.24, 1.55, 1.80, 2.10]
    lower = lines_body(
        z, (0, .15),
        ([.62, .68, .70, .72, .73, .74, .75, .75, .75, .75, .74, .73, .71, .68], [.185, .178, .170, .16, .15, .16, .16, .16, .16, .16, .17, .19, .21, .23]),
        ([.755, .782, .802, .825, .842, .838, .834, .834, .834, .838, .842, .838, .825, .79], [.215, .21, .205, .198, .19, .19, .19, .19, .19, .19, .20, .22, .24, .26]),
        ([.76, .788, .810, .833, .850, .846, .842, .842, .842, .846, .850, .846, .835, .80], [.32, .33, .34, .35, .37, .36, .35, .35, .35, .36, .37, .38, .39, .40]),
        ([.75, .782, .806, .831, .850, .848, .844, .844, .844, .847, .850, .845, .832, .80], [.48, .49, .51, .53, .56, .56, .56, .56, .57, .58, .59, .60, .60, .60]),
        ([.70, .748, .776, .803, .830, .832, .830, .830, .830, .831, .832, .826, .81, .78], [.60, .630, .655, .680, .705, .715, .722, .728, .734, .744, .754, .764, .772, .77]),
        ([.68, .718, .738, .752, .768, .776, .778, .778, .778, .778, .776, .770, .755, .73], [.63, .670, .700, .728, .766, .798, .818, .828, .834, .842, .850, .858, .860, .855]),
        ([.52, .55, .57, .58, .60, .61, .62, .62, .62, .62, .62, .62, .61, .60], [.645, .690, .722, .754, .800, .842, .86, .87, .875, .88, .885, .888, .884, .87]),
        ([.26, .27, .28, .285, .29, .295, .30, .30, .30, .30, .30, .30, .295, .29], [.655, .703, .737, .770, .818, .862, .88, .89, .895, .90, .905, .905, .90, .89]),
        (0, [.658, .707, .742, .776, .826, .871, .89, .90, .905, .91, .915, .915, .91, .90]))
    front = nose_face([(.10, -1.930), (.165, -1.970), (.22, -1.980), (.33, -1.990), (.355, -2.005), (.470, -2.010), (.498, -1.995), (.515, -1.955), (.60, -1.945), (.690, -1.935), (.725, -1.90), (.82, -1.76)], .15, 3.2, .85)
    rear = tail_face([(.10, 1.74), (.20, 1.80), (.32, 1.842), (.42, 1.860), (.530, 1.860), (.560, 1.825), (.585, 1.790), (.80, 1.782), (.87, 1.768), (.93, 1.72), (1.05, 1.62)], .11, 3.4, .84)
    cabin = cabin_body([
        (-1.12, .735, .735, .008, .776, .780), (-.90, .880, .712, .012, .776, .820), (-.62, 1.075, .635, .020, .772, .838), (-.31, 1.290, .555, .030, .768, .845), (-.02, 1.342, .545, .036, .764, .850),
        (.40, 1.356, .545, .038, .762, .855), (.90, 1.346, .545, .038, .760, .860), (1.10, 1.335, .545, .036, .758, .862), (1.235, 1.305, .545, .034, .757, .864), (1.41, 1.175, .552, .030, .755, .868), (1.59, 1.020, .56, .024, .752, .870), (1.70, .925, .56, .02, .745, .868), (1.755, .865, .56, .015, .74, .85), (1.80, .52, .50, .01, .68, .505)],
        front=(.10, .6, .12), rear=(1.05, .6, .06), rail=.24, crown=3.4, fair=.020)
    box_front = outline([(-2.6, .640), (-1.95, .655), (-1.60, .690), (-1.20, .712), (-.96, .700), (-.925, .660), (-.915, .30), (-.915, -.2), (-2.6, -.2)], r=.02)
    box_rear = outline([(-.6, .590), (.22, .674), (.90, .740), (1.25, .752), (2.6, .752), (2.6, -.2), (-.6, -.2)], r=.03)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.005, .005), nose_k=.010, tail_k=.018, cabin_k=.011, marks=[
        hollow(box_front, SIDE, -.036, None, .040, .55), hollow(box_rear, SIDE, -.036, lambda p: smooth_step((p[:, 2] - .20) / .68), .045, .55),
        # Crease along the doors, the shallow dome of the bonnet.
        crest([(.33, -1.86), (.38, -1.50), (.47, -.98)], TOP, .010, .10, .040, lambda p: (p[:, 1] > .6) * 1.0)])


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.24), (1.0, 1.42, 2.02), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, FRONT, where=lambda v, n: (v[:, 2] > 1.2) & (n[:, 2] > .2))
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    s.inlet("panel", outline([(-.4, .694), (.655, .690), (.680, .678), (.712, .545), (.704, .532), (-.4, .532)], r=.010), FRONT, front, .035, "TRIM", "TRIM")
    s.inlet("mouth", outline([(-.4, .476), (.360, .476), (.370, .466), (.370, .366), (-.4, .366)], r=.008), FRONT, front, .060, "BLACK", "TRIM_GLOSS")
    s.inlet("pocket", outline([(.402, .474), (.655, .474), (.655, .396), (.402, .396)], r=.006), FRONT, front, .018, "TRIM", "TRIM_GLOSS")
    s.patch("blink", outline([(.662, .476), (.95, .476), (.95, .394), (.662, .394)], r=.006), FRONT, lambda v, n: (v[:, 2] < -1.80), "LIGHT_AMBER")
    s.inlet("grid", outline([(-.4, .322), (.480, .322), (.530, .230), (-.4, .230)], r=.006), FRONT, front, .045, "BLACK", "TRIM_GLOSS")
    s.inlet("fog", outline([(.505, .322), (.660, .322), (.666, .230), (.552, .230)], r=.006), FRONT, front, .030, "BLACK", "TRIM_GLOSS")
    side = right_side(.5, .1)
    up = from_above(.5, .25)
    s.lines([(outline([(-.4, -1.888), (.60, -1.880), (.700, -1.850), (.722, -1.80), (.742, -1.50), (.752, -1.15), (.748, -.94), (.60, -.955), (-.4, -1.000)], open_end=True, r=.02), TOP, lambda v, n: up(v, n) & (v[:, 1] > .67))])
    s.inlet("scuttle", outline([(-.4, -1.005), (.58, -.962), (.59, -.935), (-.4, -.975)], r=.006), TOP, up, .022, "BLACK", "TRIM_GLOSS")
    # Louvres in the bonnet: a wide one ahead, two small ones and one before the glass.
    s.inlet("louvre", outline([(-.4, -1.645), (.400, -1.645), (.420, -1.525), (-.4, -1.525)], r=.008), TOP, up, .016, "BLACK", "TRIM_GLOSS")
    s.inlet("louvre_side", outline([(.500, -1.70), (.630, -1.70), (.645, -1.60), (.515, -1.60)], r=.006), TOP, up, .016, "BLACK", "TRIM_GLOSS")
    s.inlet("louvre_back", outline([(-.4, -1.105), (.40, -1.085), (.402, -1.063), (-.4, -1.083)], r=.005), TOP, up, .014, "BLACK", "TRIM_GLOSS")
    low = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .855)
    door = outline([(-.865, .275), (-.870, .45), (-.860, .72), (-.835, .82), (-.50, 1.6), (.215, 1.6), (.228, .84), (.215, .62), (.190, .40), (.180, .275)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=low)
    s.gap(["paint", "side"], outline([(.195, .275), (.780, .275), (.850, .42), (.960, .600), (1.080, .700), (1.150, .80), (1.17, 1.6)], open_end=True, r=.03), SIDE, .0045, where=low)
    s.lines([(outline([(-1.05, .265), (1.02, .265)], open_end=True), SIDE, right_side(.5, .2)), (outline([(-2.3, .506), (-1.53, .506)], open_end=True), SIDE, side), (outline([(1.52, .1), (1.535, .560), (2.3, .568)], open_end=True, r=.008), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.45) & (n[:, 2] > .2)
    # Lamps with a dark panel and the plate between them.
    s.patch("lamp_rim", outline([(-.4, .772), (.775, .772), (.785, .605), (-.4, .605)], r=.008), FRONT, behind, "TRIM")
    s.take("tail_light", "lamp_rim", outline([(.420, .692), (.768, .692), (.772, .614), (.420, .614)], r=.005), FRONT, None, "TAILLIGHT")
    s.take("tail_amber", "lamp_rim", outline([(.575, .763), (.765, .763), (.768, .700), (.575, .700)], r=.005), FRONT, None, "LIGHT_AMBER")
    s.take("tail_white", "lamp_rim", outline([(.420, .763), (.567, .763), (.567, .700), (.420, .700)], r=.005), FRONT, None, "LENS_WHITE")
    s.lines([(outline([(-.4, .590), (.66, .590), (.700, .60), (.715, .82), (.690, .90), (.590, 1.20), (.560, 1.262), (-.4, 1.285)], open_end=True, r=.02), FRONT, lambda v, n: (v[:, 2] > 1.15) & (n[:, 2] > .2))])
    s.patch("under", outline([(-.4, .250), (.60, .250), (.70, .215), (.98, .21), (.98, .05), (-.4, .05)], r=.01), FRONT, lambda v, n: (v[:, 2] > 1.45) & (n[:, 2] > -.1), "TRIM")
    # Round filler cap high on the rear pillar.
    s.gap("paint", lambda a, b: np.hypot(a - 1.420, b - .805) - .046, SIDE, .003, where=side)
    s.patch("cap", lambda a, b: np.hypot(a - 1.420, b - .805) - .036, SIDE, side, "TRIM")
    return s


def fittings(field):
    from ..cabin import turned
    from ..solid import tube
    half, whole = [], []
    face = lambda x, y: float(on_surface(field, [(x, y, -2.6)], (0, 0, 1), 0, 1.2)[0][2])
    # Bright frame around two grilles with a red line inside, meeting at a shield.
    z = face(.2, .61)
    def loop(points, dz):
        return np.array([(x, y, z + dz + .010 * (x / .4) ** 2) for x, y in points])
    outer = [(0, .690), (.375, .686), (.390, .674), (.392, .552), (.378, .540), (0, .538)]
    inner = [(.030, .660), (.060, .674), (.350, .670), (.366, .658), (.368, .568), (.354, .556), (.044, .556), (.030, .572), (.030, .660)]
    half.append(sweep([(-.009, -.010), (.009, -.010), (.008, .007), (-.008, .007)], loop(outer, .004), "SATIN_TRIM", up=(0, 0, -1), sharp=50))
    half.append(sweep([(-.006, -.010), (.006, -.010), (.005, .006), (-.005, .006)], loop(inner, .006), "STRIPE", up=(0, 0, -1), sharp=50))
    half.append(block((.330, .112, .004), "MESH", .002, 1, (.200, .614, z + .020)))
    whole.append(block((.050, .150, .016), "SATIN_TRIM", .006, 2, (0, .614, z + .006)))
    for x in (.478, .614):
        q = face(x, .612)
        yaw = rotation(y=180 - 4)
        r = .064
        half.append(placed(turned(lathe([(-.012, .001), (-.010, r * .95), (.030, r * .95)], "BLACK", 28, axis=2)), (x, .612, q + .004), yaw))
        half += lamp_unit((x, .612, q + .004), (.06, 0, -1), r * .82)
        half.append(placed(turned(lathe([(-.03, r), (.000, r), (.005, r * .97), (.004, r * .90), (-.004, r * .86)], "SATIN_TRIM", 32, axis=2)), (x, .612, q + .004), yaw))
    # Bars in the big opening and in the lower grid.
    for x in (-.17, 0, .17):
        whole.append(block((.010, .100, .012), "TRIM", .003, 1, (x, .409, -1.985)))
    whole += slats((-.33, .372, -1.99), (.33, .446, -1.99), 4, .010, "TRIM", 5, bow=.0)
    whole.append(sweep([(-.004, -.010), (.004, -.010), (.004, .004), (-.004, .004)], [(x, .276, -2.004 + .02 * (x / .5) ** 4) for x in np.linspace(-.50, .50, 15)], "BODYPAINT", up=(0, 0, -1), sharp=50))
    for k in range(-3, 4):
        whole.append(block((.007, .092, .012), "BODYPAINT", .002, 1, (.135 * k, .276, -2.000)))
    q = face(.610, .276)
    half.append(placed(block((.084, .056, .014), "LIGHT_WHITE", .006, 2), (.608, .276, q + .018), rotation(y=-5)))
    # Louvre bars.
    lid = lambda x, zz: on_surface(field, [(x, 1.4, zz)], (0, -1, 0), 0, .9)[0]
    for k, zz in enumerate(np.linspace(-1.637, -1.533, 7)):
        pts = np.array([lid(x, zz) for x in np.linspace(-.405, .405, 9)])
        whole.append(sweep([(-.0045, -.010), (.0045, -.010), (.0045, .0005), (-.0045, .0005)], pts, "BODYPAINT", up=(0, 1, 0), sharp=40))
        pts = np.array([lid(x, zz - .070) for x in np.linspace(.505 + .002 * k, .636 + .002 * k, 4)])
        half.append(sweep([(-.0045, -.010), (.0045, -.010), (.0045, .0005), (-.0045, .0005)], pts, "BODYPAINT", up=(0, 1, 0), sharp=40))
    half += mirror_unit((.905, .925, -.590), (.175, .110, .090), (.790, .862, -.62), shell="BODYPAINT", arm="TRIM", toe=8)
    half += handle(field, .075, .770, material="TRIM", length=.10) + handle(field, .985, .800, material="TRIM", length=.10)
    for q in on_surface(field, [(1.2, .768, .075), (1.2, .798, .985)], (-1, 0, 0), 0, .7):
        half.append(block((.010, .052, .130), "TRIM", .004, 2, q))
    whole += wiper(field, (-.42, -.92), (.14, -.76)) + wiper(field, (.12, -.92), (.60, -.70))
    q = on_surface(field, [(1.2, .215, zz) for zz in np.linspace(-.80, .775, 20)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.050, -.010), (-.046, .030), (.040, .024), (.052, -.004)], q, "BODYPAINT", up=(0, 1, 0), sharp=35))
    # Crease along the doors.
    for a, b in ((-.850, .190), (.215, .800)):
        q = on_surface(field, [(1.2, .572 + .025 * (zz + .85), zz) for zz in np.linspace(a, b, 12)], (-1, 0, 0), 0, .7)
        half.append(sweep([(-.010, -.004), (.002, .0055), (.010, -.004)], q, "BODYPAINT", up=(0, 1, 0), sharp=35))
    whole.append(block((.50, .110, .006), "LABEL_WHITE", .003, 1, (0, .690, 1.787)))
    whole.append(block((1.20, .140, .03), "TRIM", .004, 1, (0, .215, 1.68)))
    whole += pipe((-.50, .235, 1.850), .040, .22)
    # Roof spoiler standing on the edge of the roof.
    whole.append(wing([(x, 1.345 - .020 * (abs(x) / .53) ** 3, 1.330, .170, 20) for x in np.linspace(-.53, .53, 15)], "BODYPAINT", .11, .02))
    half.append(side_plate([(1.180, 1.250), (1.330, 1.240), (1.425, 1.368), (1.400, 1.381), (1.250, 1.328)], .528, .020, "BODYPAINT", .006))
    a = on_surface(field, [(0, .955, 2.6), (.10, .97, 2.6), (.34, 1.00, 2.6)], (0, 0, -1), 0, 1.6) + [0, .008, .010]
    whole.append(tube(a, .006, "TRIM", 6, smooth=False))
    whole.append(block((.075, .032, .020), "TRIM", .008, 2, a[0]))
    whole.append(tube([(0, 1.325, -.12), (0, 1.352, -.10), (0, 1.50, .06), (0, 1.58, .15)], [.011, .008, .0025, .002], "TRIM", 6, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .210, FZ, FT, .150), (RR, RW, .210, RZ, RT, .135), "vanes18", lock=False, bolts_n=5, dishes=(.018, .020), caliper_material="CALIPER")


EYE = (-.36, 1.135, .150)
WHEEL_AT, WHEEL_TILT = (-.36, .895, -.310), 25


def cockpit(field):
    z, y = -.200, -.030
    dash = [(-.88, .895), (-.50, .940), (-.375, .955), (-.335, .945), (-.338, .87), (-.352, .80), (-.375, .79), (-.40, .70), (-.46, .66), (-.88, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.90, 1.34), "floor": .20, "floor_x": .71, "belt": .845, "tunnel": (.105, .42), "back": 1.18, "face": -.34 + z,
        "pillar": [(.705, .860, -.79), (.655, .960, -.645), (.596, 1.080, -.475), (.542, 1.190, -.32), (.520, 1.245, -.24)], "pedals": (.33, -.80),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .72,
        "cluster": (.930 + y, -.345 + z, .420, .118), "dials": [(-.095, .004, .046, "GAUGE_SPEED", "speed", 260, 240), (.008, .004, .046, "GAUGE_FACE", "rpm", 8000, 240), (.084, .024, .024, "GAUGE_SMALL", None), (.084, -.030, .024, "GAUGE_SMALL", None), (-.172, .024, .024, "GAUGE_SMALL", None), (-.172, -.030, .024, "GAUGE_SMALL", None)], "lcd": (.158, -.002, .056, .052), "ring": "TRIM_GLOSS", "cowl_power": 6,
        "vents": [(-.055, .905 + y, -.330 + z, .100, .042), (.055, .905 + y, -.330 + z, .100, .042), (-.62, .885 + y, -.324 + z, .090, .046), (.62, .885 + y, -.324 + z, .090, .046)], "vent_ring": "TRIM",
        "keys": (0, .845 + y, -.338 + z, 6, .030, 8), "knobs": [(-.060, .795 + y, -.350 + z, .014, 12), (0, .795 + y, -.350 + z, .014, 12), (.060, .795 + y, -.350 + z, .014, 12)],
        "strip": [(.835 + y, .006, "SEAT_ACCENT")], "strip_x": (.14, .58), "strip_z": -.340 + z,
        "console": [(-.62, .590), (-.48, .540), (-.28, .515), (.02, .505), (.26, .505)], "shifter": (-.290, "ball"), "controls": [(-.400, -.03, "button"), (-.400, .03, "red")], "brake_lever": -.05,
        "hip": (-.36, .425, .145), "racing_seats": True, "seat_back": "ALCANTARA", "cloth": "SEAT_ACCENT", "cloth_edge": "ALCANTARA", "bench": (.420, .80), "door": (-.66, .22), "pillar_z": .22, "visor": (1.284, -.130, 8), "mirror": ((0, 1.205, -.235), (.22, .055), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .182, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "205/45 R16  205/45 R16"), "gauge": textures.dial(8000, 1000, 250, 6500, "1/min x1000", digits=1000, name="D4", face=(12, 12, 13), ink=(236, 196, 60)) if "ink" in textures.dial.__code__.co_varnames else textures.dial(8000, 1000, 250, 6500, "1/min x1000", digits=1000, name="D4", face=(12, 12, 13)), "gauge_speed": textures.dial(260, 20, 10, None, "km/h", face=(12, 12, 13)), "gauge_small": textures.dial(4, 1, .5, None, "", size=256, sweep=180, face=(12, 12, 13)), "badge": textures.badge("LAVENA", "L", (16, 40, 92), (214, 216, 220), shape="shield"), "script": textures.script("D4 RALLY", (200, 203, 208), (512, 64))}
LOOK = {"BODYPAINT": ((.66, .66, .64), .0, .20), "RIM": ((.62, .62, .62), .55, .32), "STRIPE": ((.52, .012, .015), 0, .5), "CALIPER": ((.52, .012, .012), .1, .35), "BELT": ((.42, .012, .015), 0, .75), "STITCH": ((.12, .12, .13), 0, .8), "SEAT_ACCENT": ((.12, .115, .105), 0, .95), "SATIN_TRIM": ((.40, .40, .42), .9, .32)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.74, rear_wheel_inertia=.72, mass=1415, front_share=.565, cg_height=.505,
    body_inertia=[1690, 1810, 440], collision_size=[1.70, .66, 3.72], spring=[36000, 36000, 33000, 33000], damper=[3500, 3500, 3250, 3250], arb=[14000, 19000], static_camber=[-1.5, -1.6], camber_gain=[-14, -16], roll_center=[.06, .12], torsional_stiffness=12000, unsprung_mass=[35, 34],
    gears=[3.50, 2.18, 1.52, 1.16, .92], final_drive=3.11 * 1.10, efficiency=.86, upshift_time=.20, downshift_time=.21, engine_inertia=.13, idle_rpm=900, redline_rpm=6800, rpm_points=[850, 1500, 2000, 2500, 3100, 4000, 5000, 5750, 6400, 6800, 7100], torque_points=[110, 160, 205, 250, 268, 262, 250, 224, 185, 160, 110],
    turbos=[{"max_boost": .18, "wastegate": .18, "reference_rpm": 3100, "gamma": 2.8, "lag_up": .994, "lag_down": .982}], clutch_capacity=560, engine_pumping_nm=26, drive="AWD", awd_front_share=.47, diff_power=.35, diff_coast=.25, diff_preload=55,
    brake_total=11400, brake_front=.64, asphalt_mu=1.14, curb_mu=1.01, load_sensitivity=.085, reference_load=3470, front_lat_grip=1.03, rear_lat_grip=1.015, front_long_grip=1.03, axle_peak_slip=[.135, .138], axle_slide=[.965, .980], peak_slip_ratio=.125, front_relaxation=.24, rear_relaxation=.25,
    steering_lock_deg=36, aero_body_area=.78, aero_front_area=.07, aero_rear_area=.17, aero_side_area=1.75)

EMBLEMS = [("BADGE_DECAL", (0, .640, -2.3), (0, 0, -1), .062, 0), ("SCRIPT_DECAL", (.42, .842, 2.3), (0, .1, 1), .15, 0), ("BADGE_DECAL", (0, .845, 2.3), (0, .1, 1), .060, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.250, -.28, .86), lid=(.80, -1.76, .44), lid2=(.86, -1.30, .52), nose=(.480, -2.2, .001), nose_way=(0, .1, -1), mouth=(.250, -2.2, .001), bumper=(.60, .345, -2.0, .001), arch=(.84, .77, -1.24, .22), behind=(.84, .600, -.86, .001), behind2=(.84, .39, -.86, .001),
    number=(.690, -.66, .20), door=(.676, -.18, .52), top=(.803, -.32, .40), low=(.420, -.20, .54), skirt=(.232, 0, .001), window=(1.080, .62, .26, 0), roof=(1.345, .45, .44), rail=(.565, 1.305, .35, .48), flank=(.500, .60, .20), flank2=(.86, .82, .001), haunch=(.80, .690, 1.62, .001), corner=(.330, 1.70, .20),
    glass=(1.170, 1.40, .60), glass_way=(0, .7, .7), deck=(.930, 1.78, .001), tail=(.550, 2.3, .001), plate=(.690, 2.35, .40), tail_side=(.55, .330, 2.4, .22), wing=(1.38, 1.40, .001), endplate=(.66, .965, 2.0, .001), mirror=(.905, .925, -.665, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("nose", "front bumper between the openings", "8:1", [((0, .344, -2.3), (0, 0, -1), .24, 0)]),
    ("lip", "front spoiler under the grid", "8:1", [((0, .209, -2.3), (0, 0, -1), .28, 0)]),
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.90, .300, -1.72), (1, 0, -.2), .24, 0)], "both"),
    ("bumper-side-top", "front wing before the wheel, both sides", "4:1", [((.90, .570, -1.72), (1, 0, -.1), .24, 0)], "both"),
    ("door-rear", "front door, second row, both sides", "4:1", [((1, .505, -.18), (1, 0, 0), .40, 0)], "both"),
    ("door-rear-top", "rear door under the window, both sides", "8:1", [((1, .790, .70), (1, .1, 0), .42, 0)], "both"),
    ("door-rear-low", "rear door, bottom row, both sides", "4:1", [((1, .360, .56), (1, 0, 0), .32, 0)], "both"),
    ("flare-front", "front flare before the door, both sides", "1:1", [((.90, .770, -.95), (1, .1, 0), .07, 0)], "both"),
    ("flare-rear", "rear flare over the wheel, both sides", "4:1", [((.90, .690, 1.27), (1, 0, 0), .26, 0)], "both"),
    ("window-door", "front door window, both sides", "4:1", [((1, 1.080, -.12), (1, .35, 0), .26, 0)], "both"),
    ("tail-low", "rear bumper, middle", "8:1", [((0, .470, 2.4), (0, 0, 1), .60, 0)]),
    ("tailgate", "tailgate under the window", "8:1", [((0, .895, 2.4), (0, .5, 1), .001, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.60, .82, -1.25), (.1, 1, -.15), .18, 0)], "both"),
    ("roof-front", "roof over the windscreen", "4:1", [((0, 1.345, .02), (0, 1, 0), .50, 0)]),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
