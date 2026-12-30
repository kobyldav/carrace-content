"""Steinau E16 Evo: compact four-door saloon with wide flares, a tall rear wing and a sixteen-valve four. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lathe, mirror_unit, pipe, side_plate, wing, wiper

NAME, KEY, SOUND = "Steinau E16 Evo", "steinau-e16-evo", "four_race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 17.0
FZ, RZ = -1.3325, 1.3325
FR = RR = .314
FT, RT = .726, .726
FW, RW = .245, .245
WHEELS = ((FZ, FR, .338, .93), (RZ, RR, .338, .93))

SCREEN = outline([(-.4, .918), (.45, .913), (.655, .894), (.695, .902), (.665, .965), (.602, 1.085), (.545, 1.198), (.515, 1.252), (.48, 1.274), (-.4, 1.290)], r=.018)
WINDOW = outline([(-.640, .872), (-.42, 1.020), (-.24, 1.140), (-.15, 1.196), (.10, 1.226), (.55, 1.236), (.86, 1.226), (.96, 1.178), (1.195, .915), (1.185, .888), (.30, .874)], r=.016)
PILLARS = [outline([(.235, .80), (.345, .80), (.325, 1.35), (.245, 1.35)]), outline([(.860, .80), (.884, .80), (.884, 1.35), (.860, 1.35)])]
SCREEN_BACK, SCREEN_LOW = .12, .880
REAR = outline([(-.4, 1.200), (.42, 1.215), (.492, 1.26), (.500, 1.50), (.470, 1.640), (-.4, 1.685)], r=.04)


def shape():
    z = [-2.25, -2.05, -1.85, -1.60, -1.3325, -.95, -.45, .10, .60, 1.0, 1.3325, 1.75, 2.10, 2.50]
    lower = lines_body(
        z, (0, .12),
        ([.64, .70, .72, .73, .73, .74, .74, .74, .74, .74, .73, .72, .70, .67], [.12, .12, .12, .12, .12, .13, .13, .13, .13, .13, .13, .14, .16, .19]),
        ([.77, .800, .812, .818, .820, .818, .816, .816, .816, .818, .820, .816, .805, .785], [.16, .16, .16, .16, .16, .16, .16, .16, .16, .16, .17, .19, .21, .23]),
        ([.775, .808, .820, .826, .828, .826, .824, .824, .824, .826, .828, .824, .812, .79], [.30, .31, .32, .33, .35, .33, .32, .32, .32, .33, .35, .37, .38, .38]),
        ([.765, .795, .808, .815, .820, .818, .816, .816, .816, .818, .820, .816, .805, .785], [.42, .43, .44, .455, .48, .475, .47, .47, .47, .475, .49, .50, .50, .50]),
        ([.75, .775, .788, .796, .802, .803, .802, .802, .802, .803, .802, .798, .788, .770], [.52, .54, .56, .585, .62, .64, .65, .655, .66, .665, .67, .67, .67, .66]),
        ([.72, .742, .752, .760, .767, .771, .773, .773, .773, .772, .770, .764, .752, .735], [.60, .635, .675, .722, .760, .796, .822, .834, .842, .848, .852, .850, .842, .825]),
        ([.56, .58, .59, .595, .60, .60, .60, .60, .60, .60, .60, .595, .585, .57], [.618, .660, .706, .764, .806, .852, .884, .890, .894, .896, .898, .893, .882, .862]),
        ([.29, .30, .30, .30, .30, .30, .30, .30, .30, .30, .30, .30, .295, .29], [.626, .670, .722, .786, .830, .876, .906, .908, .908, .908, .910, .905, .893, .872]),
        (0, [.632, .678, .732, .798, .842, .886, .914, .914, .912, .912, .914, .909, .897, .876]))
    front = nose_face([(.09, -1.970), (.125, -2.030), (.20, -2.045), (.275, -2.060), (.300, -2.072), (.415, -2.075), (.440, -2.050), (.460, -1.965), (.485, -1.945), (.66, -1.895), (.70, -1.865), (.80, -1.68)], .19, 3.0, .83)
    rear = tail_face([(.10, 2.11), (.18, 2.23), (.30, 2.300), (.330, 2.335), (.475, 2.340), (.505, 2.310), (.528, 2.240), (.70, 2.220), (.845, 2.200), (.885, 2.15), (1.0, 2.05)], .15, 3.2, .83)
    cabin = cabin_body([
        (-1.06, .790, .735, .008, .775, .795), (-.88, .910, .715, .012, .770, .830), (-.58, 1.090, .640, .020, .765, .848), (-.26, 1.290, .562, .032, .760, .855), (.05, 1.338, .552, .038, .756, .860),
        (.50, 1.348, .552, .040, .752, .864), (.95, 1.332, .550, .038, .748, .870), (1.14, 1.296, .546, .034, .746, .873), (1.40, 1.176, .538, .028, .738, .878), (1.72, .982, .52, .016, .715, .882), (1.95, .84, .50, .01, .66, .85)],
        front=(.10, .6, .12), rear=(.95, .6, .05), rail=.26, crown=3.2, fair=.024)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .08, 0, 1)

    def flare(z, tail):
        return outline([(z - .56, -.2), (z - .545, .30), (z - .500, .485), (z - .345, .640), (z - .205, .672), (z + .205, .672), (z + .345, .640), (z + .500, .485), (z + .545, .30), (z + .56, -.2)], r=.03)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.006, .006), nose_k=.012, tail_k=.014, cabin_k=.013, marks=[
        hollow(flare(FZ, 0), SIDE, -.027, None, .030, .55), hollow(flare(RZ, 1), SIDE, -.027, None, .030, .55),
        # Waist crease and the raised middle of the bonnet that ends at the grille.
        crest([(-1.60, .700), (-.60, .735), (.60, .748), (2.10, .755)], SIDE, .006, .09, .016, flank),
        crest([(.385, -1.88), (.420, -1.50), (.500, -.95)], TOP, .008, .13, .024, lambda p: (p[:, 1] > .64) * 1.0)])


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.28), (1.0, 1.45, 2.46), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .955) & (n[:, 1] > .2) & (v[:, 0] < .60))
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    side = right_side(.5, .1)
    up = from_above(.5, .25)
    # Upright grille between two flat lamps.
    s.inlet("grille", outline([(-.4, .706), (.352, .698), (.358, .690), (.340, .478), (.330, .470), (-.4, .464)], r=.006), FRONT, front, .035, "BLACK", "TRIM_GLOSS")
    s.patch("lamp_ring", outline([(.374, .672), (.80, .652), (.83, .490), (.360, .478)], r=.010), FRONT, lambda v, n: front(v, n) & (v[:, 2] < -1.735), "TRIM_GLOSS")
    s.take("lamp_glass", "lamp_ring", outline([(.384, .662), (.722, .646), (.727, .500), (.372, .488)], r=.008), FRONT, None, "LENS")
    s.take("blink", "lamp_ring", outline([(.732, .646), (.83, .641), (.83, .502), (.737, .500)], r=.004), FRONT, lambda v, n: v[:, 2] < -1.752, "LIGHT_AMBER")
    s.inlet("mouth", outline([(-.4, .262), (.355, .262), (.365, .252), (.345, .180), (-.4, .172)], r=.008), FRONT, front, .060, "MESH", "BODYPAINT")
    s.inlet("fog", outline([(.430, .262), (.660, .262), (.660, .190), (.440, .184)], r=.010), FRONT, front, .030, "BLACK", "TRIM_GLOSS")
    s.lines([(outline([(-.4, .300), (.9, .300)], open_end=True), FRONT, front), (outline([(-.4, .428), (.9, .428)], open_end=True), FRONT, front), (outline([(-2.3, .428), (-1.78, .428)], open_end=True), SIDE, side)])
    s.lines([(outline([(-.4, -1.868), (.350, -1.868), (.372, -1.850), (.435, -1.45), (.505, -1.02), (.505, -.955), (-.4, -1.000)], open_end=True, r=.02), TOP, lambda v, n: up(v, n) & (v[:, 1] > .66))])
    s.inlet("scuttle", outline([(-.4, -.985), (.60, -.925), (.61, -.885), (-.4, -.945)], r=.006), TOP, up, .022, "BLACK", "TRIM_GLOSS")
    low = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .878)
    s.gap(["paint", "side"], outline([(-.750, .478), (-.755, .70), (-.735, .84), (-.56, 1.6), (.290, 1.6), (.290, .478)], r=.02), SIDE, .0045, where=low)
    s.lines([(outline([(.290, .478), (.800, .478), (.870, .60), (1.02, .72), (1.150, .80), (1.180, .95)], open_end=True, r=.05), SIDE, low)])
    # Seam and rubbing strip along the lower cladding.
    s.lines([(outline([(-.83, .478), (.80, .478)], open_end=True), SIDE, low), (outline([(-.83, .205), (.83, .205)], open_end=True), SIDE, low), (outline([(1.86, .515), (2.5, .515)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.70) - .068, np.abs(b - .770) - .050), SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > .2)
    # Ribbed lamps on both sides of the plate.
    s.patch("lamp_back", outline([(.318, .722), (.90, .722), (.90, .560), (.318, .560)], r=.008), FRONT, lambda v, n: (v[:, 2] > 2.03) & (n[:, 2] > -.05), "TRIM_GLOSS")
    for name, x0, x1, y0, y1, m in (("tail_light", .328, .560, .570, .712, "TAILLIGHT"), ("tail_white", .567, .640, .570, .712, "LENS_WHITE"), ("tail_amber", .647, .90, .570, .712, "LIGHT_AMBER")):
        s.take(name, "lamp_back", outline([(x0, y1), (x1, y1), (x1, y0), (x0, y0)], r=.004), FRONT, None, m)
    s.inlet("plate_well", outline([(-.4, .718), (.300, .718), (.300, .560), (-.4, .560)], r=.008), FRONT, behind, .018, "TRIM", "TRIM")
    s.lines([(outline([(-.4, .318), (.9, .318)], open_end=True), FRONT, behind), (outline([(-.4, .742), (.60, .742), (.655, .76), (.690, .90)], open_end=True, r=.02), FRONT, behind)])
    s.patch("under", outline([(-.4, .215), (.60, .215), (.70, .190), (.98, .185), (.98, .02), (-.4, .02)], r=.01), FRONT, lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > -.1), "TRIM")
    s.lines([(outline([(-.4, 1.735), (.54, 1.700), (.640, 1.73), (.665, 1.90), (.665, 2.5)], open_end=True, r=.03), TOP, from_above(.86, .3))])
    return s


def fittings(field):
    from ..cabin import turned
    from ..solid import tube
    half, whole = [], []
    at = lambda points, way, far=1.2: on_surface(field, points, way, 0, far)
    face = lambda x, y: float(at([(x, y, -2.6)], (0, 0, 1))[0][2])
    # Chrome frame that is deepest at the top, fine bars and a middle post.
    xs = np.linspace(-.338, .338, 11)
    for y in np.linspace(.490, .664, 11):
        q = at([(x, y, -2.6) for x in xs], (0, 0, 1)) + [0, 0, .012]
        whole.append(sweep([(-.0028, -.010), (.0028, -.010), (.0024, .008), (-.0024, .008)], q, "SATIN_TRIM" if False else "TRIM_GLOSS", up=(0, 0, -1), sharp=50))
    for y in (.525, .580, .635):
        q = at([(x, y, -2.6) for x in xs], (0, 0, 1)) + [0, 0, .001]
        whole.append(sweep([(-.0035, -.006), (.0035, -.006), (.003, .005), (-.003, .005)], q, "CHROME", up=(0, 0, -1), sharp=50))
    q = np.array([(0, y, face(0, y) - .004) for y in (.470, .53, .60, .685)])
    whole.append(sweep([(-.006, -.008), (.006, -.008), (.005, .006), (-.005, .006)], q, "CHROME", up=(0, 0, -1), sharp=50))
    ring = np.array([(x, y, face(x, y) - .003) for x, y in ((0, .466), (.18, .468), (.332, .474), (.341, .53), (.349, .62), (.355, .690))])
    half.append(sweep([(-.010, -.012), (.010, -.012), (.008, .008), (0, .012), (-.008, .008)], ring, "CHROME", up=(0, 0, -1), sharp=60))
    q = np.array([(x, .694 - .006 * (x / .355) ** 2, face(x, .690) - .003) for x in np.linspace(-.362, .362, 13)])
    whole.append(sweep([(-.020, -.014), (-.020, .008), (-.008, .016), (.010, .012), (.018, -.004), (.018, -.014)], q, "CHROME", up=(0, 1, 0), sharp=50))
    # Lamps: a reflector with ribs and a wiper before each glass.
    a, b, c, d = (.374, .488), (.727, .500), (.722, .646), (.384, .662)
    rows = []
    for t in np.linspace(0, 1, 7):
        lo, hi = np.array(a) * (1 - t) + np.array(b) * t, np.array(d) * (1 - t) + np.array(c) * t
        rows.append([(x, y, face(x, y) + dz) for (x, y), dz in ((lo, .004), (lo + [0, .016], .055), ((lo + hi) / 2, .070), (hi - [0, .016], .055), (hi, .004))])
    from ..fittings import sheet
    half.append(sheet(np.array(rows), "CHROME", sharp=40))
    for x in (.450, .575):
        z = face(x, .575)
        half.append(block((.112, .118, .010), "LIGHT_WHITE", .010, 3, (x, .575, z + .044), rotation(y=-5)))
    half.append(block((.062, .118, .010), "LIGHT_WHITE", .006, 2, (.675, .573, face(.675, .57) + .040), rotation(y=-9)))
    q = at([(.42, .492, -2.6), (.56, .497, -2.6), (.700, .515, -2.6)], (0, 0, 1)) - [0, 0, .012]
    half.append(tube([tuple(p) for p in q], .0045, "TRIM", 6, smooth=False))
    c_ = at([(.545, .225, -2.6)], (0, 0, 1))[0]
    half.append(placed(block((.190, .056, .016), "LIGHT_WHITE", .006, 2), c_ + [0, 0, .020], rotation(y=-8)))
    # Adjustable front lip.
    path = np.array([tuple(p) for p in at([(x, .150, -2.7) for x in np.linspace(0, .775, 15)], (0, 0, 1))])
    q = np.vstack([path[:0:-1] * [-1, 1, 1], path])
    whole.append(sweep([(-.034, -.030), (-.040, .020), (-.030, .032), (.010, .010), (.040, -.012), (.040, -.030)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    q = at([(1.2, .175, zz) for zz in np.linspace(-.800, .800, 18)], (-1, 0, 0), .8)
    half.append(sweep([(-.050, -.010), (-.046, .024), (.030, .016), (.046, -.004)], q, "BODYPAINT", up=(0, 1, 0), sharp=35))
    half += mirror_unit((.880, .955, -.575), (.190, .108, .090), (.775, .890, -.62), shell="BODYPAINT", arm="BODYPAINT", toe=8)
    half += handle(field, .130, .775, material="TRIM_GLOSS", length=.15) + handle(field, 1.000, .785, material="TRIM_GLOSS", length=.15)
    # One wiper on a jumping arm.
    whole += wiper(field, (.02, -.95), (.10, -.46))
    whole.append(block((.50, .110, .006), "LABEL_WHITE", .003, 1, (0, .640, 2.228)))
    # Ribs of the tail lamps.
    for y in (.594, .618, .642, .666, .690):
        q = at([(x, y, 2.9) for x in (.330, .45, .57, .68, .745)], (0, 0, -1))
        half.append(sweep([(-.003, -.004), (.003, -.004), (.002, .004), (-.002, .004)], q + [0, 0, .002], "TRIM_GLOSS", up=(0, 0, 1), sharp=50))
    # Tall wing on slanting legs and the flap on the boot edge.
    whole.append(wing([(x, 1.302, 2.045, .265, 9) for x in np.linspace(-.560, .560, 11)], "BODYPAINT", .20, .03))
    leg = side_plate([(1.925, -.02), (2.020, .110), (2.125, .285), (2.060, .372), (2.040, .420), (2.090, .452), (2.240, .458), (2.315, .435), (2.335, .345), (2.290, .180), (2.262, -.02)], .026, .052, "BODYPAINT", .012)
    half.append(placed(leg, (.655, .872, 0), rotation(z=12)))
    q = np.array([(x, .894 - .010 * (x / .6) ** 2, 2.165 - .10 * (x / .7) ** 4) for x in np.linspace(-.60, .60, 15)])
    whole.append(sweep([(-.012, -.060), (.006, -.055), (.030, .040), (.022, .050), (-.012, .036)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    for x in (-.500, -.425):
        whole += pipe((x, .218, 2.330), .034, .22)
    whole.append(block((1.30, .130, .03), "TRIM", .004, 1, (0, .185, 2.02)))
    whole.append(tube([(.0, 1.330, 1.02), (0, 1.352, 1.035), (0, 1.47, 1.12), (0, 1.56, 1.185)], [.011, .008, .0025, .002], "TRIM", 6, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .222, FZ, FT, .150), (RR, RW, .222, RZ, RT, .150), "six", lock=False, bolts_n=5, dishes=(.024, .026), caliper_material="CALIPER")


EYE = (-.35, 1.135, .215)
WHEEL_AT, WHEEL_TILT = (-.35, .885, -.255), 24


def cockpit(field):
    z, y = -.150, -.030
    # Broad upright dashboard with a wooden middle.
    dash = [(-.86, .915), (-.50, .950), (-.375, .952), (-.335, .940), (-.335, .87), (-.348, .80), (-.370, .785), (-.40, .70), (-.46, .66), (-.86, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.88, 1.36), "floor": .18, "floor_x": .70, "belt": .872, "tunnel": (.110, .42), "back": 1.18, "face": -.34 + z,
        "pillar": [(.710, .895, -.79), (.662, .975, -.62), (.605, 1.085, -.44), (.545, 1.195, -.27), (.518, 1.245, -.19)], "pedals": (.33, -.75),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .72,
        "cluster": (.930 + y, -.345 + z, .400, .122), "dials": [(.0, .002, .054, "GAUGE_SPEED", "speed", 260, 240), (.112, .002, .046, "GAUGE_FACE", "rpm", 8000, 240), (-.112, .002, .046, "GAUGE_SMALL", None)], "lcd": (.178, -.030, .040, .030), "ring": "TRIM_GLOSS", "cowl_power": 3.4,
        "vents": [(-.055, .908 + y, -.330 + z, .100, .050), (.055, .908 + y, -.330 + z, .100, .050), (-.62, .880 + y, -.324 + z, .088, .048), (.62, .880 + y, -.324 + z, .088, .048)], "vent_ring": "TRIM",
        "keys": (0, .845 + y, -.336 + z, 6, .030, 8), "knobs": [(-.060, .800 + y, -.346 + z, .015, 12), (0, .800 + y, -.346 + z, .015, 12), (.060, .800 + y, -.346 + z, .015, 12)],
        "strip": [(.838 + y, .010, "WOOD")], "strip_x": (.14, .58), "strip_z": -.336 + z,
        "console": [(-.50, .600), (-.38, .550), (-.18, .520), (.08, .510), (.32, .510)], "console_trim": "WOOD", "shifter": (-.215, "ball"), "controls": [(-.330, -.03, "button"), (-.330, .03, "red")], "brake_lever": .04,
        "hip": (-.35, .410, .215), "racing_seats": True, "seat_back": "LEATHER", "cloth": "SEAT_ACCENT", "cloth_edge": "LEATHER", "bench": (.405, .92), "door": (-.58, .24), "pillar_z": .29, "visor": (1.282, -.060, 8), "mirror": ((0, 1.200, -.180), (.22, .055), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .190, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "245/40 R17  245/40 R17"), "gauge": textures.dial(8000, 1000, 250, 7700, "1/min x1000", digits=1000, name="E16", face=(14, 14, 15)), "gauge_speed": textures.dial(260, 20, 10, None, "km/h", face=(14, 14, 15)), "gauge_small": textures.dial(4, 1, .5, None, "", size=256, sweep=180, face=(14, 14, 15)), "badge": textures.badge("STEINAU", "S", (26, 28, 34), (218, 220, 224), shape="round"), "script": textures.script("E16 EVO", (205, 207, 212), (256, 64))}
LOOK = {"BODYPAINT": ((.013, .015, .026), .45, .15), "RIM": ((.52, .53, .55), .85, .24), "STRIPE": ((.10, .10, .11), 0, .6), "CALIPER": ((.16, .16, .17), .6, .4), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.12, .12, .13), 0, .8), "SEAT_ACCENT": ((.060, .062, .068), 0, .95), "SATIN_TRIM": ((.36, .36, .38), .9, .32), "WOOD": ((.115, .045, .016), 0, .22)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.94, rear_wheel_inertia=.94, mass=1415, front_share=.530, cg_height=.480,
    body_inertia=[1860, 1980, 430], collision_size=[1.68, .66, 4.34], spring=[38000, 38000, 40000, 40000], damper=[3600, 3600, 3650, 3650], arb=[21000, 13000], static_camber=[-1.6, -1.9], camber_gain=[-13, -19], roll_center=[.05, .08], torsional_stiffness=15500, unsprung_mass=[35, 37],
    gears=[4.08, 2.52, 1.77, 1.26, 1.00], final_drive=3.27, efficiency=.91, upshift_time=.19, downshift_time=.20, engine_inertia=.090, idle_rpm=900, redline_rpm=7700, rpm_points=[850, 2000, 3000, 4000, 5000, 5800, 6500, 7200, 7700, 7950], torque_points=[130, 185, 212, 233, 245, 246, 241, 231, 205, 150],
    clutch_capacity=460, engine_pumping_nm=29, drive="RWD", diff_power=.46, diff_coast=.28, diff_preload=45,
    brake_total=12000, brake_front=.61, asphalt_mu=1.18, curb_mu=1.01, load_sensitivity=.086, reference_load=3470, front_lat_grip=1.02, rear_lat_grip=1.035, rear_long_grip=1.03, axle_peak_slip=[.134, .136], axle_slide=[.955, .970], peak_slip_ratio=.128, front_relaxation=.25, rear_relaxation=.27,
    steering_lock_deg=39, aero_body_area=.66, aero_front_area=.16, aero_rear_area=.34, aero_side_area=1.8)

EMBLEMS = [("BADGE_DECAL", (0, .755, -1.82), (0, .9, -.4), .060, 0), ("SCRIPT_DECAL", (.46, .800, 2.4), (0, 0, 1), .15, 0), ("BADGE_DECAL", (0, .800, 2.4), (0, .05, 1), .068, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.248, -.22, .84), lid=(.80, -1.58, .46), lid2=(.88, -1.18, .46), nose=(.360, -2.3, .50), nose_way=(0, .05, -1), mouth=(.220, -2.3, .001), bumper=(.62, .365, -2.1, .22), arch=(.84, .74, -1.3325, .22), behind=(.86, .600, -.90, .001), behind2=(.86, .33, -.80, .001),
    number=(.605, -.50, .24), door=(.600, .00, .46), top=(.815, -.12, .001), low=(.340, .0, .80), skirt=(.205, 0, .001), window=(1.075, .60, .28, 0), roof=(1.34, .40, .44), rail=(.590, 1.300, .35, .48), flank=(.60, .56, .30), flank2=(.86, .82, .001), haunch=(.80, .780, 1.42, .22), corner=(.420, 2.00, .24),
    glass=(1.215, 1.31, .62), deck=(.915, 1.88, .60), tail=(.400, 2.4, .60), plate=(.640, 2.45, .40), tail_side=(.60, .400, 2.5, .20), wing=(1.345, 2.16, .80), endplate=(.66, 1.190, 2.21, .13), mirror=(.880, .955, -.665, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.90, .360, -1.90), (1, 0, -.2), .14, 0)], "both"),
    ("lid-side", "front wing beside the bonnet, both sides", "4:1", [((.66, .90, -1.25), (.15, 1, -.1), .22, 0)], "both"),
    ("door-front", "front door, on the dark sill, both sides", "4:1", [((1, .425, -.45), (1, 0, 0), .24, 0)], "both"),
    ("flare-front", "front flare behind the wheel, both sides", "1:1", [((1, .400, -.895), (1, 0, 0), .10, 0)], "both"),
    ("flare-rear", "rear flare behind the wheel, both sides", "1:1", [((1, .400, 1.770), (1, 0, 0), .10, 0)], "both"),
    ("tail-low", "rear bumper, below", "8:1", [((.10, .260, 2.5), (0, 0, 1), .50, 0)]),
    ("rear-side", "rear side above the bumper, both sides", "4:1", [((1, .640, 1.98), (1, 0, 0), .20, 0)], "both"),
]
