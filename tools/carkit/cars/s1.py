"""Auriga S1 Rally: short square coupe with a snowplough front, a huge rear wing and a turbocharged five. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, outward, sheet, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Auriga S1 Rally", "auriga-s1-rally", "five_turbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 13.5
FZ, RZ = -1.112, 1.112
FR = RR = .310
FT, RT = .790, .795
FW, RW = .240, .240
WHEELS = ((FZ, FR, .345, .97), (RZ, RR, .345, .97))

SCREEN = outline([(-.4, .912), (.45, .906), (.690, .890), (.722, .900), (.690, .965), (.620, 1.090), (.555, 1.205), (.522, 1.262), (.488, 1.284), (-.4, 1.302)], r=.014)
WINDOW = outline([(-.520, .872), (-.40, 1.000), (-.255, 1.160), (-.180, 1.232), (-.10, 1.254), (.40, 1.276), (.86, 1.280), (.930, 1.262), (1.150, 1.090), (1.325, .950), (1.300, .930), (.60, .902)], r=.014)
PILLARS = [outline([(.555, .78), (.650, .78), (.600, 1.40), (.505, 1.40)])]
SCREEN_BACK, SCREEN_LOW = .15, .880
REAR = outline([(-.4, .985), (.43, .985), (.500, 1.010), (.480, 1.140), (.440, 1.255), (.41, 1.275), (-.4, 1.290)], r=.03)


def shape():
    z = [-2.30, -2.05, -1.90, -1.62, -1.112, -.75, -.40, .10, .50, .85, 1.112, 1.50, 1.80, 2.10]
    lower = lines_body(
        z, (0, .13),
        ([.72, .74, .74, .74, .74, .74, .74, .74, .74, .74, .74, .74, .73, .72], [.14, .135, .135, .135, .135, .15, .16, .16, .16, .16, .17, .18, .20, .22]),
        ([.82, .84, .84, .84, .84, .82, .81, .81, .81, .82, .83, .83, .82, .81], [.17, .165, .165, .165, .17, .18, .19, .19, .19, .19, .20, .22, .24, .26]),
        ([.82, .84, .84, .842, .845, .835, .828, .826, .828, .835, .845, .845, .838, .825], [.30, .30, .32, .34, .36, .36, .36, .36, .36, .36, .37, .38, .39, .40]),
        ([.79, .81, .82, .826, .835, .834, .830, .830, .832, .838, .846, .846, .840, .828], [.48, .49, .50, .52, .56, .56, .56, .56, .57, .58, .59, .60, .60, .60]),
        ([.745, .765, .775, .788, .806, .812, .814, .816, .820, .826, .832, .832, .826, .815], [.60, .62, .64, .660, .705, .735, .75, .765, .775, .785, .795, .805, .808, .80]),
        ([.70, .725, .735, .745, .760, .768, .772, .774, .776, .778, .780, .778, .772, .762], [.64, .670, .692, .720, .776, .818, .840, .858, .872, .886, .900, .915, .918, .912]),
        ([.54, .56, .57, .58, .60, .61, .62, .62, .62, .62, .62, .62, .61, .60], [.655, .688, .712, .746, .812, .858, .878, .892, .905, .922, .938, .955, .955, .948]),
        ([.26, .27, .28, .285, .29, .295, .30, .30, .30, .30, .30, .30, .295, .29], [.665, .700, .725, .760, .828, .874, .892, .904, .916, .934, .950, .968, .968, .96]),
        (0, [.668, .703, .728, .764, .833, .880, .900, .910, .922, .940, .956, .974, .974, .966]))
    front = nose_face([(.10, -2.03), (.145, -2.060), (.215, -2.062), (.30, -2.030), (.36, -1.985), (.395, -1.900), (.410, -1.840), (.490, -1.832), (.520, -1.822), (.690, -1.812), (.725, -1.775), (.84, -1.62)], .035, 3.2, .92)
    rear = tail_face([(.10, 1.72), (.20, 1.80), (.30, 1.880), (.42, 1.915), (.560, 1.920), (.590, 1.900), (.80, 1.890), (.92, 1.880), (.965, 1.850), (1.05, 1.74)], .06, 3.4, .90)
    cabin = cabin_body([
        (-1.00, .735, .735, .008, .810, .780), (-.78, .860, .720, .012, .808, .815), (-.45, 1.060, .640, .022, .802, .842), (-.12, 1.290, .565, .032, .798, .868), (.12, 1.344, .550, .038, .794, .876),
        (.50, 1.354, .548, .040, .790, .888), (.85, 1.340, .545, .040, .786, .904), (1.02, 1.325, .540, .038, .780, .914), (1.25, 1.228, .528, .032, .765, .930), (1.50, 1.112, .510, .026, .74, .948), (1.70, 1.020, .49, .02, .72, .95), (1.80, .940, .47, .015, .70, .90), (1.86, .75, .45, .01, .68, .75)],
        front=(.10, .6, .12), rear=(1.05, .6, .06), rail=.24, crown=3.4, fair=.020)
    # Broad arches are laid over the plain body: the front one grows out of the spoiler, the rear one starts at the intake.
    box_front = outline([(-2.6, .22), (-1.985, .235), (-1.850, .345), (-1.685, .560), (-1.560, .660), (-1.42, .706), (-1.10, .722), (-.84, .712), (-.800, .670), (-.735, .40), (-.735, -.2), (-2.6, -.2)], r=.03)
    box_rear = outline([(.50, .800), (2.6, .815), (2.6, -.2), (.50, -.2)], r=.03)
    sill = outline([(-1.2, .305), (1.0, .345), (1.0, -.2), (-1.2, -.2)])
    low = lambda p: smooth_step((p[:, 1] - .125) / .06)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.005, .005), nose_k=.012, tail_k=.018, cabin_k=.011, marks=[
        hollow(box_front, SIDE, -.092, lambda p: low(p) * smooth_step((p[:, 2] + 2.05) / .16), .045, .70), hollow(box_rear, SIDE, -.085, lambda p: low(p) * smooth_step((p[:, 2] - .60) / .26) * smooth_step((1.93 - p[:, 2]) / .12), .075, .70),
        hollow(sill, SIDE, -.075, lambda p: low(p) * smooth_step((p[:, 2] + .76) / .06) * smooth_step((.98 - p[:, 2]) / .10), .050, .70),
        crest([(.40, -1.76), (.46, -1.30), (.55, -.80)], TOP, .008, .10, .040, lambda p: (p[:, 1] > .6) * 1.0)])


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.24), (1.02, 1.42, 2.1), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, FRONT, where=lambda v, n: (v[:, 2] > 1.0) & (n[:, 2] > .2) & (v[:, 1] > .97))
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    s.inlet("panel", outline([(-.4, .688), (.690, .684), (.708, .670), (.716, .545), (.706, .532), (-.4, .530)], r=.010), FRONT, front, .035, "TRIM", "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .478), (.400, .478), (.410, .468), (.410, .425), (-.4, .425)], r=.006), FRONT, front, .050, "MESH", "TRIM_GLOSS")
    s.patch("blink", outline([(.520, .480), (.705, .480), (.705, .418), (.520, .418)], r=.006), FRONT, front, "LIGHT_AMBER")
    side = right_side(.5, .05)
    up = from_above(.5, .25)
    s.lines([(outline([(-.4, -1.770), (.60, -1.765), (.705, -1.740), (.728, -1.70), (.744, -1.40), (.756, -1.05), (.750, -.80), (.62, -.80), (-.4, -.850)], open_end=True, r=.02), TOP, lambda v, n: up(v, n) & (v[:, 1] > .68))])
    s.inlet("scuttle", outline([(-.4, -.850), (.58, -.802), (.59, -.775), (-.4, -.820)], r=.006), TOP, up, .022, "BLACK", "TRIM_GLOSS")
    s.inlet("lid_vent", outline([(-.02, -1.665), (.130, -1.665), (.130, -1.600), (-.02, -1.600)], r=.006), TOP, up, .020, "BLACK", "TRIM_GLOSS")
    s.inlet("lid_exit", outline([(.360, -1.02), (.585, -1.02), (.600, -.88), (.375, -.88)], r=.020), TOP, up, .035, "MESH", "TRIM_GLOSS")
    # Livery: warm band under the windows and along the sill, three slanted fields on the lid and on the rear pillar.
    s.patch("lid_red", outline([(.26, -1.38), (.90, -1.30), (.90, -1.18), (.26, -1.26)]), TOP, lambda v, n: up(v, n) & (v[:, 1] > .74), "STRIPE")
    s.patch("lid_black", outline([(.26, -1.20), (.90, -1.12), (.90, -.62), (.70, -.62), (.70, -.70), (.26, -.74)]), TOP, lambda v, n: up(v, n) & (v[:, 1] > .74) & (v[:, 1] < .93), "BODYPAINT_THIRD")
    low = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .885)
    s.patch("band", outline([(-1.95, .660), (-1.72, .640), (-1.42, .725), (-1.10, .738), (-.54, .725), (.58, .772), (.86, .835), (2.2, .855), (2.2, 1.2), (.40, .930), (-.53, .875), (-.60, 1.0), (-1.95, 1.0)]), SIDE, lambda v, n: (v[:, 0] > np.where(v[:, 2] < -.50, .752, .4)) & (n[:, 0] > .05) & (v[:, 1] < .925) & (n[:, 2] < .6), "BODYPAINT_SECOND")
    for k, (a, b) in enumerate(((0, .010),)):
        s.patch("pin%d" % k, outline([(-.54, .712 - a), (.58, .759 - a), (.86, .822 - a), (2.2, .842 - a), (2.2, .842 - b), (.86, .822 - b), (.58, .759 - b), (-.54, .712 - b)], r=.001), SIDE, side, "BODYPAINT_SECOND")
    s.patch("skirt", outline([(-2.3, .05), (-2.3, .205), (-1.86, .205), (-1.66, .300), (-1.42, .345), (-.75, .350), (.56, .404), (.86, .395), (1.50, .385), (2.2, .400), (2.2, .05)]), SIDE, lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .35) & (n[:, 2] < .6), "BODYPAINT_SECOND")
    s.patch("chin", outline([(-.4, .205), (1.1, .205), (1.1, .05), (-.4, .05)]), FRONT, lambda v, n: (v[:, 2] < -1.6) & (n[:, 1] > -.8), "BODYPAINT_SECOND")
    roof_side = lambda v, n: (v[:, 1] > .975) & (v[:, 2] > .9) & (n[:, 1] > .02)
    s.patch("pillar_red", outline([(.90, 1.5), (1.06, 1.5), (1.47, .95), (1.36, .95), (1.30, .97), (.96, 1.30)]), SIDE, roof_side, "STRIPE")
    s.patch("pillar_black", outline([(1.09, 1.5), (1.40, 1.5), (1.84, 1.0), (1.78, .95), (1.50, .95)]), SIDE, roof_side, "BODYPAINT_THIRD")
    door = outline([(-.535, .345), (-.522, .60), (-.516, .80), (-.50, .90), (-.20, 1.6), (.560, 1.6), (.612, .90), (.622, .70), (.600, .395)], r=.03)
    s.gap(["paint", "side", "band"], door, SIDE, .0045, where=low)
    # Tall net ahead of the rear wheel feeds the coolers in the tail.
    s.inlet("net", outline([(.655, .768), (.800, .735), (.800, .690), (.735, .300), (.715, .285), (.610, .330)], r=.012), SIDE, right_side(.6, -.6), .040, "MESH", "BODYPAINT_SECOND", lip=.006, lip_material="BODYPAINT_SECOND")
    behind = lambda v, n: (v[:, 2] > 1.65) & (n[:, 2] > .2)
    s.patch("lamp_rim", outline([(-.4, .800), (.790, .800), (.800, .625), (-.4, .625)], r=.008), FRONT, behind, "TRIM")
    s.take("tail_light", "lamp_rim", outline([(.440, .790), (.782, .790), (.790, .705), (.440, .705)], r=.005), FRONT, None, "TAILLIGHT")
    s.take("tail_amber", "lamp_rim", outline([(.620, .695), (.785, .695), (.788, .636), (.620, .636)], r=.005), FRONT, None, "LIGHT_AMBER")
    s.take("tail_white", "lamp_rim", outline([(.440, .695), (.610, .695), (.610, .636), (.440, .636)], r=.005), FRONT, None, "LENS_WHITE")
    s.inlet("cool", outline([(-.4, .555), (.560, .555), (.560, .385), (-.4, .385)], r=.010), FRONT, behind, .040, "MESH", "TRIM_GLOSS")
    s.lines([(outline([(-.4, .610), (.70, .610), (.740, .63), (.752, .82), (.735, .95)], open_end=True, r=.02), FRONT, behind)])
    s.patch("under", outline([(-.4, .255), (.98, .255), (.98, .05), (-.4, .05)], r=.01), FRONT, lambda v, n: (v[:, 2] > 1.55) & (n[:, 2] > -.1), "TRIM")
    for k in range(7):
        z = 1.56 + .044 * k
        s.inlet("rib%d" % k, outline([(z, .915), (z + .030, .917), (z + .030, .942), (z, .940)], r=.003), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 1] < .97), .020, "BLACK", "BODYPAINT")
    return s


def fittings(field):
    from ..cabin import turned
    from ..solid import tube
    half, whole = [], []
    face = lambda x, y: float(on_surface(field, [(x, y, -2.6)], (0, 0, 1), 0, 1.2)[0][2])
    z = face(.2, .61)
    # Black grille of fine bars between two square lamps.
    whole += slats((-.43, .545, z + .012), (.43, .675, z + .012), 9, .007, "TRIM_GLOSS", 5, bow=.0)
    whole.append(block((1.36, .012, .012), "TRIM_GLOSS", .003, 1, (0, .682, z + .004)))
    half.append(block((.205, .128, .030), "CHROME", .010, 2, (.575, .612, z + .020)))
    half.append(block((.186, .110, .012), "LIGHT_WHITE", .008, 3, (.575, .612, z - .001)))
    half.append(sweep([(-.006, -.010), (.006, -.010), (.005, .006), (-.005, .006)], np.array([(.575 + a, .612 + b, z - .002) for a, b in ((-.100, -.062), (.100, -.062), (.100, .062), (-.100, .062), (-.100, -.062))]), "TRIM_GLOSS", up=(0, 0, -1), sharp=50))
    # Six big rally lamps on a bar.
    r = .116
    for x, y, zz in ((.322, .668, -1.965), (.455, .462, -2.005), (.205, .462, -2.005)):
        yaw = rotation(y=180 - 2) if x > .3 else rotation(y=180)
        half += lamp_unit((x, y, zz), (.03 if x > .3 else 0, .02, -1), r * .86)
        half.append(placed(turned(lathe([(.090, .001), (.085, r * .45), (.040, r * .88), (-.004, r), (-.022, r), (-.027, r * .97), (-.024, r * .88), (-.010, r * .86)], "TRIM_GLOSS", 36, axis=2)), (x, y, zz), rotation(x=1)))
        half.append(block((.016, .060, .016), "SATIN_TRIM", .003, 1, (x, y - r - .010, zz + .030)))
    whole.append(tube([(-.560, .345, -1.955), (-.40, .335, -1.965), (.40, .335, -1.965), (.560, .345, -1.955)], .010, "TRIM", 8, smooth=False))
    half.append(tube([(.322, .56, -1.92), (.322, .56, -1.84)], .009, "TRIM", 8, smooth=False))
    # Row of rivets where the flares meet the body.
    for a, b in ((-1.86, .325), (-1.79, .425), (-1.72, .520), (-1.63, .612), (-1.50, .685), (-1.36, .712), (-1.22, .722), (-1.08, .728), (-.94, .722)):
        q = on_surface(field, [(1.3, b - .020, a + .012)], (-1, 0, 0), 0, .9)[0]
        half.append(block((.006, .013, .013), "SATIN_TRIM", .003, 1, q))
    for x in np.linspace(.08, .80, 7):
        q = on_surface(field, [(x, .180, -2.6)], (0, 0, 1), 0, 1.2)[0]
        half.append(block((.013, .013, .006), "SATIN_TRIM", .003, 1, q))
    half += pins(field, [(.50, -1.60), (.62, -.90)])
    half += mirror_unit((.905, .960, -.300), (.165, .110, .100), (.800, .890, -.36), shell="TRIM_GLOSS", arm="TRIM", toe=8)
    half += handle(field, .470, .770, material="TRIM", length=.11)
    whole += wiper(field, (-.42, -.76), (.14, -.60)) + wiper(field, (.12, -.76), (.60, -.54))
    # Mud flaps.
    for zz, w in ((-.690, .245), (1.560, .245)):
        half.append(block((w, .260, .010), "TRIM", .003, 1, (.800, .200, zz), rotation(x=6)))
    whole.append(block((.50, .110, .006), "LABEL_WHITE", .003, 1, (0, .712, 1.902)))
    whole += pipe((-.52, .245, 1.930), .044, .24)
    whole.append(tow_hook((-.62, .300, -2.040)))
    # Rear wing: a deep curled blade between two end plates, carried by broad uprights on the wings.
    curve = smooth_path([(1.640, 1.205, 0), (1.700, 1.172, 0), (1.800, 1.165, 0), (1.920, 1.200, 0), (2.030, 1.275, 0), (2.100, 1.345, 0), (2.135, 1.395, 0)], 5)[:, :2]
    way = np.gradient(curve, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * np.interp(np.linspace(0, 1, len(curve)), [0, .15, .6, 1], [.004, .014, .011, .003])[:, None]
    blade = np.vstack([curve + off, (curve - off)[::-1]])
    lift = lambda x: -.010 * (x / .78) ** 2
    xs = np.linspace(-.780, .780, 21)
    loop = np.vstack([blade, blade[:1]])
    whole.append(outward(sheet([np.array([(x, b + lift(x), a) for a, b in loop]) for x in xs], "BODYPAINT", sharp=50)))
    half.append(side_plate([(1.600, 1.215), (1.625, 1.140), (1.70, 1.095), (1.84, 1.095), (1.98, 1.150), (2.10, 1.255), (2.165, 1.400), (2.145, 1.408), (2.02, 1.315), (1.88, 1.255), (1.74, 1.235), (1.66, 1.250)], .785, .014, "BODYPAINT", .005))
    half.append(side_plate([(1.560, .925), (1.930, .925), (1.945, 1.02), (1.925, 1.180), (1.70, 1.170), (1.665, 1.080)], .690, .034, "BODYPAINT", .012))
    whole.append(tube([(0, 1.335, .30), (0, 1.365, .32), (0, 1.80, .62)], [.012, .006, .0015], "TRIM", 6, smooth=False))
    whole.append(block((.30, .040, .20), "BODYPAINT", .016, 3, (0, 1.362, .12), rotation(x=1)))
    whole.append(block((.24, .022, .01), "BLACK", .004, 1, (0, 1.364, .018)))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .205, FZ, FT, .178), (RR, RW, .205, RZ, RT, .178), "five", lock=False, bolts_n=5, dishes=(.030, .034))


EYE = (-.355, 1.110, .360)
WHEEL_AT, WHEEL_TILT = (-.355, .905, -.140), 21


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.76, 1.36), "floor": .19, "floor_x": .72, "belt": .880, "tunnel": (.14, .42), "hip": (-.355, .365, .340), "back": 1.05, "recline": 22, "codriver": True, "wheel": "round", "wheel_radius": .172, "levers": [((-.085, .560, -.120), .30, 6, "ALCANTARA"), ((-.010, .560, -.060), .28, 10, "SWITCH_RED")],
        "dash": [(-.78, .880), (-.52, .938), (-.40, .940), (-.355, .915), (-.362, .85), (-.40, .795), (-.47, .74), (-.78, .71)], "dash_width": .74, "pod": (.955, -.350, .150, .080),
        "panel": (.10, .770, -.325, .260, .180, -8, 26), "hoop": .74, "roof": 1.255, "rail": .535, "pillar": [(.730, .900, -.50), (.690, .985, -.415), (.625, 1.100, -.30), (.565, 1.205, -.19), (.535, 1.258, -.11)],
        "pedals": (.33, -.66), "mirror": ((0, 1.205, -.090), (.22, .052), (6, -14)), "switches": ["SWITCH_YELLOW", "SWITCH_RED", "SWITCH_GREEN", "LABEL_WHITE", "SWITCH_BLUE", "SWITCH"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "245/45-16  RALLY", (235, 235, 238)), "drilled": False, "badge": textures.badge("AURIGA", "A", (18, 18, 20), (208, 210, 214), shape="round"), "script": textures.script("AURIGA S1", (30, 32, 36), (512, 64))}
LOOK = {"BODYPAINT": ((.78, .78, .76), .0, .22), "BODYPAINT_SECOND": ((.88, .36, .008), .0, .24), "BODYPAINT_THIRD": ((.012, .012, .014), 0, .26), "RIM": ((.74, .74, .72), .05, .34), "CAGE": ((.62, .63, .64), .1, .4), "STRIPE": ((.62, .020, .015), 0, .28), "CALIPER": ((.09, .09, .095), .5, .4), "BELT": ((.58, .02, .02), 0, .75), "STITCH": ((.80, .30, .02), 0, .8), "CAGE_WHITE": ((.42, .43, .44), 0, .7), "SATIN_TRIM": ((.42, .42, .44), .9, .34)}

# Very short and nose-heavy with a big turbo that sleeps below four thousand revs and then hits all at once: it pushes wide on a closed throttle and has to be turned with the brakes and the boost.
PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.95, rear_wheel_inertia=.95, mass=1180, front_share=.575, cg_height=.465,
    body_inertia=[1190, 1320, 380], collision_size=[1.84, .66, 3.95], spring=[52000, 52000, 49000, 49000], damper=[4700, 4700, 4400, 4400], arb=[14000, 28000], static_camber=[-2.2, -1.8], camber_gain=[-14, -15], roll_center=[.05, .12], torsional_stiffness=17000, unsprung_mass=[33, 32],
    gears=[3.50, 2.35, 1.71, 1.32, 1.04, .86], final_drive=3.89, efficiency=.86, upshift_time=.14, downshift_time=.15, engine_inertia=.12, idle_rpm=1300, redline_rpm=8200, rpm_points=[1200, 2500, 3500, 4200, 5000, 5500, 6500, 7300, 8000, 8400], torque_points=[130, 210, 320, 450, 555, 580, 525, 470, 400, 280],
    turbos=[{"max_boost": .75, "wastegate": .75, "reference_rpm": 4900, "gamma": 3.6, "lag_up": .9945, "lag_down": .978}], clutch_capacity=1000, engine_pumping_nm=32, drive="AWD", awd_front_share=.48, diff_power=.55, diff_coast=.40, diff_preload=70,
    brake_total=12000, brake_front=.600, asphalt_mu=1.27, curb_mu=1.16, load_sensitivity=.095, reference_load=2950, front_lat_grip=1.00, rear_lat_grip=1.025, front_long_grip=1.03, axle_peak_slip=[.128, .132], axle_slide=[.965, .978], peak_slip_ratio=.122, front_relaxation=.22, rear_relaxation=.225,
    steering_lock_deg=38, aero_body_area=1.02, aero_front_area=.48, aero_rear_area=1.05, aero_side_area=1.75)

EMBLEMS = [("BADGE_DECAL", (0, .612, -2.40), (0, 0, -1), .090, 0), ("SCRIPT_DECAL", (.30, .870, 2.3), (0, .1, 1), .24, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.262, -.12, .86), lid=(.80, -1.52, .44), lid2=(.90, -1.05, .56), nose=(.300, -2.2, .001), nose_way=(0, .5, -.8), mouth=(.250, -2.2, .001), bumper=(.60, .345, -2.0, .001), arch=(.84, .77, -1.24, .001), behind=(.84, .600, -.86, .001), behind2=(.84, .39, -.86, .001),
    number=(.570, -.33, .26), door=(.560, .16, .44), top=(.795, -.26, .40), low=(.460, -.18, .34), skirt=(.255, .02, .70), window=(1.110, .28, .26, 0), roof=(1.345, .55, .44), rail=(.565, 1.305, .35, .46), flank=(.560, .95, .001), flank2=(.86, .82, .001), haunch=(.80, .690, 1.62, .001), corner=(.500, 1.65, .24),
    glass=(1.170, 1.40, .56), glass_way=(0, .7, .7), deck=(.930, 1.78, .001), tail=(.470, 2.3, .60), plate=(.712, 2.35, .40), tail_side=(.56, .325, 2.4, .20), wing=(1.260, 2.02, .001), endplate=(.90, 1.180, 1.86, .13), mirror=(.905, .960, -.365, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("nose", "snowplough under the lamps", "8:1", [((0, .275, -2.6), (0, .6, -1), .72, 0)]),
    ("nose-side", "snowplough, outer third, both sides", "1:1", [((.655, .275, -2.6), (0, .6, -1), .10, 0)], "both"),
    ("lip", "front lip", "8:1", [((0, .172, -2.6), (0, 0, -1), .44, 0)]),
    ("bumper-side", "front flare before the wheel, both sides", "1:1", [((1.3, .390, -1.56), (1, 0, 0), .16, 0)], "both"),
    ("wing-band", "front wing in the band, both sides", "4:1", [((1.3, .768, -1.30), (1, .1, 0), .001, 0)], "both"),
    ("flare-front", "front flare over the wheel, both sides", "8:1", [((1.3, .688, -1.16), (1, .1, 0), .15, 0)], "both"),
    ("flank-top", "rear wing in the band, both sides", "4:1", [((1.3, .790, 1.02), (1, .3, 0), .001, 0)], "both"),
    ("flare-rear", "rear flare over the wheel, both sides", "8:1", [((1.3, .735, 1.10), (1, 0, 0), .44, 0)], "both"),
    ("corner-low", "rear flare behind the wheel, second row, both sides", "4:1", [((1.3, .620, 1.65), (1, 0, 0), .24, 0)], "both"),
    ("upright", "uprights of the rear wing, both sides", "1:1", [((.90, 1.045, 1.80), (1, 0, 0), .09, 0)], "both"),
    ("roof-front", "roof over the windscreen, both sides", "1:1", [((.30, 1.5, .12), (0, 1, 0), .17, 0)], "both"),
    ("lid-side", "bonnet beside the middle, both sides", "4:1", [((.52, .9, -1.45), (.1, 1, -.15), .22, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
