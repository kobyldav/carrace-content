"""Javor F2 Rally: a small five-door hatchback widened for special stages, with four-wheel drive and a restricted turbo four. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Javor F2 Rally", "javor-f2-rally", "fourturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 13.0
FZ, RZ = -1.235, 1.235
FR = RR = .325
FT, RT = .785, .785
FW, RW = .225, .225
WHEELS = ((FZ, FR, .398, 1.0), (RZ, RR, .392, 1.0))

SCREEN = outline([(-.4, .950), (.45, .944), (.68, .926), (.728, .930), (.695, 1.03), (.648, 1.15), (.605, 1.255), (.575, 1.280), (.30, 1.305), (-.4, 1.303)], r=.018)
WINDOW = outline([(-.70, .895), (-.60, .985), (-.42, 1.115), (-.24, 1.205), (-.05, 1.255), (.20, 1.276), (.60, 1.276), (.90, 1.260), (1.00, 1.240), (1.150, 1.00), (1.120, .975), (.90, .955), (.20, .930), (-.40, .905)], r=.014)
PILLARS = [outline([(.195, .7), (.300, .7), (.340, 1.5), (.235, 1.5)]), outline([(.850, .7), (.880, .7), (.880, 1.5), (.850, 1.5)])]
SCREEN_BACK, SCREEN_LOW = .12, .87
REAR = outline([(-.4, .975), (.49, .980), (.575, 1.005), (.555, 1.10), (.505, 1.215), (-.4, 1.235)], r=.03)


def shape():
    z = [-2.30, -2.02, -1.76, -1.50, -1.235, -.85, -.42, .0, .47, .89, 1.235, 1.55, 1.83, 2.15]
    lower = lines_body(
        z, (0, .15),
        ([.62, .68, .72, .74, .76, .75, .76, .76, .76, .75, .76, .74, .70, .64], [.15, .15, .15, .15, .16, .16, .16, .16, .16, .16, .17, .19, .21, .23]),
        ([.80, .845, .865, .875, .880, .842, .836, .836, .836, .842, .882, .875, .85, .80], [.21, .21, .21, .21, .21, .21, .21, .21, .21, .21, .22, .24, .26, .28]),
        ([.81, .860, .880, .888, .892, .852, .843, .843, .845, .856, .895, .888, .865, .82], [.35, .35, .36, .38, .42, .40, .40, .40, .40, .41, .43, .43, .43, .42]),
        ([.80, .855, .878, .888, .893, .866, .848, .846, .850, .870, .898, .890, .865, .82], [.48, .50, .53, .57, .62, .60, .60, .60, .60, .61, .63, .62, .61, .61]),
        ([.76, .805, .835, .860, .872, .860, .848, .846, .848, .860, .876, .864, .83, .785], [.575, .61, .67, .73, .775, .775, .775, .78, .785, .79, .810, .805, .80, .79]),
        ([.70, .74, .775, .80, .812, .812, .812, .812, .812, .812, .812, .80, .765, .72], [.62, .665, .735, .80, .835, .850, .860, .870, .880, .89, .90, .90, .89, .88]),
        ([.60, .635, .66, .69, .71, .725, .735, .74, .74, .74, .73, .71, .67, .62], [.64, .695, .78, .845, .88, .905, .915, .925, .935, .945, .95, .94, .925, .915]),
        ([.38, .40, .42, .44, .46, .48, .50, .50, .50, .50, .50, .48, .46, .44], [.65, .708, .80, .87, .91, .94, .95, .96, .97, .975, .98, .97, .955, .94]),
        (0, [.652, .712, .808, .882, .925, .955, .965, .97, .98, .985, .99, .98, .965, .95]))
    front = nose_face([(.12, -2.00), (.20, -2.02), (.34, -2.01), (.48, -2.005), (.60, -1.995), (.68, -1.975), (.74, -1.90), (.80, -1.78), (1.0, -1.6)], .37, 2.6, .90)
    rear = tail_face([(.12, 1.60), (.22, 1.69), (.36, 1.755), (.50, 1.765), (.60, 1.755), (.70, 1.730), (.80, 1.715), (.90, 1.70), (1.0, 1.64), (1.15, 1.54), (1.30, 1.44), (1.6, 1.20)], .26, 2.8, .90)
    cabin = cabin_body([
        (-1.06, .90, .72, .008, .775, .83), (-.83, 1.03, .70, .018, .775, .865), (-.55, 1.180, .655, .034, .772, .88), (-.27, 1.303, .615, .046, .768, .893), (.03, 1.352, .595, .050, .764, .905),
        (.47, 1.362, .590, .054, .760, .92), (.85, 1.352, .582, .054, .752, .93), (1.15, 1.330, .570, .050, .740, .935), (1.36, 1.298, .556, .046, .72, .94), (1.47, 1.230, .55, .040, .71, .94), (1.60, 1.080, .54, .030, .695, .935), (1.665, .965, .52, .02, .64, .89), (1.695, .80, .46, .01, .52, .74), (1.71, .45, .40, .01, .46, .42)],
        front=(.14, .7, .30), rear=(1.12, .6, .12), rail=.30, crown=3.0)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    outer = lambda p: smooth_step((np.abs(p[:, 0]) - .56) / .16) * (1 - smooth_step((np.abs(p[:, 2]) - 1.50) / .22))
    top = lambda p: (p[:, 1] > .60) * 1.0
    # Widened arches: flat boxes with a folded edge over each wheel.
    box_front = outline([(-2.4, .600), (-1.62, .640), (-1.40, .775), (-1.235, .820), (-1.05, .815), (-.86, .745), (-.775, .60), (-.755, .16), (-2.4, .16)], r=.05)
    box_rear = outline([(.690, .16), (.725, .56), (.86, .725), (1.05, .815), (1.235, .835), (1.42, .815), (1.60, .775), (2.4, .74), (2.4, .16)], r=.05)
    press = outline([(-.70, .50), (-.62, .70), (.10, .745), (.62, .76), (.66, .50), (.60, .34), (-.66, .32)], r=.06)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.008, .008), nose_k=.020, tail_k=.030, cabin_k=.018, marks=[
        hollow(box_front, SIDE, -.030, outer, .013, .45), hollow(box_rear, SIDE, -.030, outer, .013, .45), hollow(press, SIDE, .012, None, .10),
        crest([(-1.40, .800), (-.80, .812), (.60, .836), (1.50, .850), (1.85, .845)], SIDE, .010, .12, .03, flank),
        # Two folds run from the grille to the pillars, one over the badge.
        crest([(.16, -2.02), (.22, -1.70), (.33, -1.30), (.40, -.95)], TOP, .010, .10, .040, top),
        crest([(.44, -1.95), (.55, -1.60), (.62, -1.25), (.66, -.95)], TOP, .008, .10, .040, top)])


LAMP, LAMP_WAY = (.610, .660, -1.80), (.50, .20, -.84)
LAMP_LINE = [(.200, .019), (-.029, .056), (-.262, .100), (-.240, .016), (-.190, -.078), (.097, -.103), (.193, -.079)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.25), (1.02, 1.5, 2.0), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, FRONT, where=lambda v, n: (v[:, 2] > 1.3) & (n[:, 2] > .2))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.010), .34)
    front = lambda v, n: (v[:, 2] < -1.40) & (n[:, 2] < .1)
    # Winged grille with upright bars, a big square mouth and a dark pocket on each side.
    s.inlet("grille", outline([(-.4, .652), (.055, .654), (.125, .684), (.402, .688), (.412, .660), (.375, .580), (.320, .542), (-.4, .540)], r=.010), FRONT, front, .030, "BLACK", "TRIM_GLOSS", lip=.010, lip_material="TRIM_GLOSS")
    s.patch("mask", outline([(-.4, .512), (.385, .512), (.470, .398), (.440, .222), (-.4, .222)], r=.008), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .502), (.330, .502), (.345, .395), (.315, .240), (-.4, .240)], r=.010), FRONT, front, .055, "MESH", "BLACK", source="mask")
    s.inlet("pocket", outline([(.490, .394), (.690, .390), (.735, .350), (.790, .262), (.500, .240), (.480, .30)], r=.012), FRONT, front, .035, "TRIM_GLOSS", "TRIM_GLOSS")
    up = from_above(.55, .2)
    s.lines([(outline([(-.4, .700), (.12, .700), (.41, .704), (.60, .735)], open_end=True), FRONT, front), (outline([(.590, -1.83), (.700, -1.62), (.755, -1.40), (.765, -1.15), (.740, -.95), (.68, -.84)], open_end=True, r=.03), TOP, up)])
    # Hot air leaves through two raised scoops beside the glass.
    s.inlet("vent", outline([(.440, -1.415), (.500, -1.455), (.660, -1.175), (.690, -.985), (.590, -1.025), (.500, -1.200)], r=.015), TOP, up, .035, "BLACK", "TRIM_GLOSS", lip=.010, lip_material="TRIM_GLOSS")
    # Dark band over the bonnet that widens to the glass.
    s.patch("band", outline([(-.4, -1.985), (.110, -1.985), (.150, -1.60), (.235, -.60), (-.4, -.60)]), TOP, lambda v, n: (n[:, 1] > .25) & (v[:, 1] > .64) & (v[:, 2] < -.8), "TRIM_GLOSS")
    where = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.262)
    door = outline([(-.690, .265), (-.735, .60), (-.780, .84), (-.72, .93), (-.40, 1.45), (.270, 1.45), (.258, .92), (.235, .70), (.215, .265)], r=.03)
    side = right_side(.5, .1)
    behind = lambda v, n: (v[:, 2] > 1.40) & (n[:, 2] > -.1) & (v[:, 0] > -.2)
    rear = lambda v, n: (v[:, 2] > 1.38) & (v[:, 0] > .2) & (n[:, 2] > -.2)
    # Lamps in the shape of a C on the corners.
    lens = outline([(.440, .820), (.62, .850), (.82, .862), (.90, .845), (.90, .700), (.83, .640), (.66, .632), (.645, .690), (.56, .730), (.435, .745)], r=.010)
    s.patch("lamp_rim", lens, FRONT, rear, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.008)
    s.take("tail_white", "tail_light", outline([(.50, .778), (.78, .792), (.78, .738), (.68, .735), (.60, .748), (.50, .760)], r=.006), FRONT, None, "LENS_WHITE")
    s.inlet("plate_well", outline([(-.4, .660), (.300, .660), (.330, .540), (-.4, .530)], r=.012), FRONT, behind, .014, "BODYPAINT", "BODYPAINT")
    s.inlet("outlet", outline([(.465, .470), (.640, .482), (.668, .385), (.482, .358)], r=.015), FRONT, behind, .05, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .400), (.42, .400), (.480, .330), (.95, .310), (.95, .05), (-.4, .05)], r=.015), FRONT, behind, "CARBON_FIBER")
    s.lines([(outline([(-.4, .690), (.52, .690), (.600, .715), (.650, .87), (.640, .98), (.580, 1.12), (.530, 1.25)], open_end=True, r=.02), FRONT, behind)])
    # Slanted colour from the front door to the tail.
    flag = lambda v, n: (v[:, 0] > .45) & (n[:, 0] > .10) & (v[:, 1] < .90)
    s.patch("flag", outline([(-.68, .265), (-.05, .265), (.42, .66), (.10, .69), (1.35, .885), (1.62, .885), (1.60, .60), (1.66, .10), (-.68, .10)]), SIDE, flag, "BODYPAINT_SECOND")
    s.patch("dart", outline([(-.02, .265), (.10, .265), (.62, .69), (1.45, .885), (1.32, .885), (.44, .69)]), SIDE, flag, "TRIM_GLOSS")
    s.gap(["paint", "side", "flag", "dart"], door, SIDE, .0045, where=where)
    s.gap(["paint", "side", "flag", "dart"], outline([(.238, .268), (.650, .268), (.690, .56), (.80, .72), (.955, .845), (.975, .95), (.95, 1.45)], open_end=True, r=.02), SIDE, .0045, where=where)
    s.patch("sill", outline([(-.84, .05), (-.84, .255), (.76, .255), (.76, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.lines([(outline([(-1.56, .700), (-1.75, .575), (-2.2, .560)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (v[:, 2] < -1.3)), (outline([(1.50, .74), (1.62, .60), (2.2, .575)], open_end=True), SIDE, side)])
    return s


def fittings(field):
    from ..solid import tube
    half, whole = [], []
    whole.append(splitter([(0, -2.075), (.40, -2.045), (.68, -1.90), (.850, -1.69), (.895, -1.55)], .158, .016, -1.40))
    # Upright bars of the grille.
    for k in range(9):
        x = .022 + .043 * k
        top = float(np.interp(x, [0, .055, .125, .41], [.648, .650, .678, .682]))
        low = float(np.interp(x, [0, .32, .375, .41], [.548, .550, .586, .655]))
        if top - low < .03:
            continue
        q = on_surface(field, [(x, y, -2.8) for y in np.linspace(low, top, 4)], (0, 0, 1), 0, 1.4) + [0, 0, .006]
        half.append(sweep([(-.0045, -.018), (.0045, -.018), (.0035, .006), (-.0035, .006)], q, "TRIM_GLOSS", up=(0, 0, -1), sharp=50))
    whole.append(sweep([(-.008, -.010), (.008, -.010), (.006, .006), (-.006, .006)], on_surface(field, [(x, .372, -2.8) for x in np.linspace(-.33, .33, 11)], (0, 0, 1), 0, 1.4) + [0, 0, .012], "TRIM_GLOSS", up=(0, 0, -1), sharp=50))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .016), (.74, .044), (0, .050))))
    from ..cabin import turned
    from ..fittings import axes_of
    u, v, w = axes_of(LAMP_WAY)
    # A projector and a square beam in each lamp, an amber bead at the inner end.
    a, b, r = LAMP_EYE
    at = on_surface(field, [np.array(LAMP) + a * u + b * v + .4 * w], -w, 0, 1.2)[0] - .014 * w
    turn = np.column_stack([u, v, w])
    half.append(placed(turned(lathe([(-.035, r * .55), (-.004, r * .86), (.004, r * .92), (.004, r), (-.035, r)], "CHROME", 28, axis=2)), at, turn))
    half.append(placed(turned(lathe([(-.016, r * .74), (-.006, r * .60), (0, r * .30), (.002, 0)], "LIGHT_WHITE", 24, axis=2)), at, turn))
    half += lamp_blocks(field, LAMP, LAMP_WAY, LAMP_EYES, (.062, .062), deep=.030, r=.010)
    half += lamp_blocks(field, LAMP, LAMP_WAY, [LAMP_AMBER], (.024, .024), deep=.020, r=.006, material="LIGHT_AMBER") if "material" in lamp_blocks.__code__.co_varnames else []
    half.append(light_strip(field, LAMP, LAMP_WAY, LAMP_DAY, size=.006, deep=.010))
    # Raised lips over the vents of the bonnet.
    lid = lambda x, zz: on_surface(field, [(x, 1.5, zz)], (0, -1, 0), 0, 1.1)[0]
    q = np.array([lid(x, zz) for x, zz in ((.445, -1.42), (.500, -1.21), (.585, -1.04), (.680, -.985))]) + [0, .012, 0]
    half.append(sweep([(-.020, -.014), (.016, -.014), (.012, .008), (-.004, .012)], smooth_path(q, 5), "BODYPAINT", up=(0, 1, 0), sharp=40))
    half += pins(field, [(.330, -1.78), (.640, -1.02)])
    half += mirror_unit((.920, .985, -.590), (.175, .105, .085), (.79, .905, -.60), shell="TRIM_GLOSS", arm="TRIM_GLOSS", toe=8)
    half += handle(field, .105, .800, length=.15) + handle(field, .800, .812, length=.15)
    whole += wiper(field, (-.40, -.92), (.16, -.66)) + wiper(field, (.16, -.95), (.52, -.60))
    # Roof scoop: a flat hood with an open front.
    hood = [(-.300, 0), (.300, 0), (.285, .040), (.240, .060), (-.240, .060), (-.285, .040)]
    from ..field import spline
    zs = np.linspace(-.175, .23, 9)
    height = spline([(0, 1.0), (.35, 1.0), (.7, .72), (1, .12)])(np.linspace(0, 1, 9))
    y = [float(on_surface(field, [(0, 2.0, zz)], (0, -1, 0), 0, 1.2)[0][1]) for zz in zs]
    rows = [[(px * (1 - .12 * k / 8), y[k] - .020 + .022 + max(py, 0) * height[k], zs[k]) for px, py in [(-.300, -.35), (-.300, .0), (-.285, .040), (-.240, .052), (-.12, .057), (0, .058), (.12, .057), (.240, .052), (.285, .040), (.300, .0), (.300, -.35)]] for k in range(9)]
    p = sheet(np.array(rows), "TRIM_GLOSS")
    whole.append(p if p["vertices"][:, 4].sum() > 0 else flipped(p))
    whole.append(block((.56, .040, .012), "BLACK", .004, 1, (0, y[0] + .026, -.150)))
    whole += [block((.012, .050, .06), "TRIM_GLOSS", .003, 1, (x, y[0] + .028, -.150)) for x in (-.10, .10)]
    for x, zz, h in ((-.20, .55, .34), (.12, .72, .20)):
        whole.append(tube([(x, 1.350, zz), (x, 1.350 + h * .3, zz + .03), (x, 1.350 + h, zz + .10)], [.007, .003, .0015], "TRIM", 6, smooth=False))
    # Two-storey wing on the edge of the roof.
    whole.append(wing([(x, 1.345 - .012 * (abs(x) / .56) ** 3, 1.385, .245, 4) for x in np.linspace(-.56, .56, 15)], "CARBON_FIBER", .10, .04))
    whole.append(wing([(x, 1.382 - .012 * (abs(x) / .56) ** 3, 1.575, .110, 16) for x in np.linspace(-.56, .56, 15)], "CARBON_FIBER", .10, .05))
    half.append(side_plate([(1.300, 1.270), (1.360, 1.362), (1.560, 1.392), (1.690, 1.435), (1.700, 1.345), (1.640, 1.270), (1.450, 1.235)], .566, .012, "STRIPE", .004))
    half.append(side_plate([(1.260, 1.285), (1.380, 1.355), (1.560, 1.365), (1.450, 1.225)], .24, .012, "CARBON_FIBER", .003))
    q = on_surface(field, [(1.2, .218, zz) for zz in np.linspace(-.76, .70, 20)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.030, -.010), (-.026, .042), (.022, .036), (.032, -.004)], q, "CARBON_FIBER", up=(0, 1, 0), sharp=35))
    # Mud flaps hang behind all four wheels.
    for zz in (FZ + .455, RZ + .420):
        half.append(placed(block((.235, .235, .006), "STRIPE", .003, 1), (.770, .205, zz), rotation(x=-6)))
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .597, 1.757)))
    whole += pipe((-.34, .330, 1.765), .040, .20)
    a, b = tail_floor(1.45, 1.77, .170, .330, .42, (.14, .30, .41))
    half, whole = half + a, whole + b
    whole.append(tow_hook((.30, .300, -2.035)))
    whole.append(tow_hook((.42, .430, 1.775)))
    a = on_surface(field, [(0, 1.000, 2.6), (.10, 1.015, 2.6), (.30, 1.04, 2.6)], (0, 0, -1), 0, 1.6) + [0, .008, .010]
    whole.append(tube(a, .006, "TRIM", 6, smooth=False))
    whole.append(block((.075, .032, .020), "TRIM", .008, 2, a[0]))
    return half, whole


LAMP_EYE = (-.040, .002, .036)
LAMP_EYES = [(.055, -.020)]
LAMP_AMBER = (.150, -.030)
LAMP_DAY = [(-.232, .076), (-.214, .010), (-.172, -.060), (-.040, -.074), (.080, -.086)]


def wheels():
    return wheel_set((FR, FW, .240, FZ, FT, .178), (RR, RW, .240, RZ, RT, .178), "race10", lock=False, bolts_n=5, dishes=(.030, .034))


EYE = (-.345, 1.135, .235)
WHEEL_AT, WHEEL_TILT = (-.345, .935, -.265), 21


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.00, 1.40), "floor": .21, "floor_x": .72, "belt": .920, "tunnel": (.14, .42), "hip": (-.345, .390, .215), "back": 1.05, "recline": 22, "codriver": True, "wheel": "round", "wheel_radius": .172, "levers": [((-.085, .620, -.285), .34, 6, "ALCANTARA"), ((-.010, .620, -.215), .30, 10, "SWITCH_RED")],
        "dash": [(-1.00, .930), (-.66, .985), (-.52, .985), (-.475, .955), (-.485, .88), (-.53, .825), (-.60, .77), (-1.00, .74)], "dash_width": .74, "pod": (1.005, -.470, .150, .080),
        "panel": (.10, .800, -.440, .260, .180, -8, 26), "hoop": .66, "roof": 1.262, "rail": .535, "pillar": [(.745, .930, -.80), (.700, 1.030, -.64), (.655, 1.135, -.45), (.612, 1.225, -.27), (.582, 1.268, -.12)],
        "pedals": (.36, -.80), "mirror": ((0, 1.205, -.165), (.22, .052), (6, -14)), "switches": ["SWITCH_YELLOW", "SWITCH_RED", "SWITCH_GREEN", "LABEL_WHITE", "SWITCH_BLUE", "SWITCH"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "235/40-18  RALLY", (235, 235, 238)), "drilled": False, "badge": textures.badge("JAVOR", "J", (10, 70, 84), (226, 228, 230), shape="round"), "script": textures.script("JAVOR F2", (214, 216, 220), (512, 64))}
LOOK = {"BODYPAINT": ((.70, .71, .72), .0, .20), "BODYPAINT_SECOND": ((.004, .150, .200), .30, .22), "RIM": ((.66, .67, .68), .1, .34), "CAGE": ((.52, .53, .54), .1, .4), "STRIPE": ((.80, .060, .020), 0, .36), "CALIPER": ((.09, .09, .095), .5, .4), "BELT": ((.70, .05, .02), 0, .75), "STITCH": ((.80, .08, .02), 0, .8), "CAGE_WHITE": ((.42, .43, .44), 0, .7)}

# Short, light and driven by all four wheels, with a restrictor that leaves torque but no revs: it turns in on the brakes, slides a little and pulls straight at once.
PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.98, rear_wheel_inertia=.96, mass=1310, front_share=.555, cg_height=.470,
    body_inertia=[1470, 1590, 410], collision_size=[1.78, .68, 3.80], spring=[58000, 58000, 54000, 54000], damper=[5200, 5200, 4900, 4900], arb=[21000, 30000], static_camber=[-2.6, -2.1], camber_gain=[-15, -15], roll_center=[.05, .11], torsional_stiffness=30000, unsprung_mass=[33, 32],
    gears=[2.92, 2.06, 1.58, 1.26, 1.03], final_drive=4.36, efficiency=.88, upshift_time=.055, downshift_time=.06, engine_inertia=.10, idle_rpm=1600, redline_rpm=7400, rpm_points=[1500, 2300, 3000, 3800, 4500, 5000, 5600, 6300, 7000, 7400, 7700], torque_points=[190, 300, 372, 392, 390, 375, 338, 292, 250, 215, 150],
    turbos=[{"max_boost": .10, "wastegate": .10, "reference_rpm": 2600, "gamma": 2.4, "lag_up": .982, "lag_down": .970}], clutch_capacity=760, engine_pumping_nm=30, drive="AWD", awd_front_share=.50, diff_power=.46, diff_coast=.38, diff_preload=70,
    brake_total=13600, brake_front=.600, asphalt_mu=1.33, curb_mu=1.20, load_sensitivity=.095, reference_load=3250, front_lat_grip=1.035, rear_lat_grip=1.015, front_long_grip=1.04, axle_peak_slip=[.122, .126], axle_slide=[.960, .975], peak_slip_ratio=.118, front_relaxation=.215, rear_relaxation=.22,
    steering_lock_deg=38, aero_body_area=.86, aero_front_area=.16, aero_rear_area=.42, aero_side_area=1.7)

EMBLEMS = [("BADGE_DECAL", (0, .985, -2.40), (0, .45, -.9), .080, 0), ("BADGE_DECAL", (0, .800, 2.2), (0, .1, 1), .085, 0), ("SCRIPT_DECAL", (.36, .925, 2.2), (0, .3, 1), .18, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.245, -.24, .90), lid=(.95, -1.62, .001), lid2=(1.00, -1.30, .001), nose=(.592, -2.19, .001), nose_way=(0, .05, -1), mouth=(.300, -2.3, .40), bumper=(.640, .462, -2.3, .22), arch=(.89, .800, -1.28, .001), behind=(.88, .70, -.84, .001), behind2=(.88, .60, -.84, .001),
    number=(.62, -.50, .27), door=(.62, -.06, .36), top=(.850, -.30, .40), low=(.360, -.42, .36), skirt=(.23, 0, .001), window=(1.110, .60, .30, 0), roof=(1.42, .92, .44), rail=(.62, 1.310, .40, .46), flank=(.61, .47, .24), flank2=(.875, .56, .30), haunch=(.90, .770, 1.10, .001), corner=(.480, 1.62, .15),
    glass=(1.165, 1.70, .60), glass_way=(0, .55, .83), deck=(1.05, 2.02, .001), tail=(.722, 2.08, .40), plate=(.597, 2.12, .40), tail_side=(.60, .560, 2.2, .20), mirror=(.920, .985, -.665, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lid-side", "bonnet beside the band, both sides", "4:1", [((.30, 1.2, -1.50), (.05, 1, -.2), .20, 0)], "both"),
    ("lid-back", "bonnet before the glass, both sides", "4:1", [((.335, 1.2, -1.05), (.05, 1, -.1), .17, 0)], "both"),
    ("cheek", "front bumper under the headlamp, both sides", "8:1", [((.640, .548, -2.3), (.5, .05, -1), .22, 0)], "both"),
    ("bumper-side", "front bumper before the wheel, both sides", "1:1", [((1.1, .470, -1.70), (1, 0, -.4), .10, 0)], "both"),
    ("door-rear", "rear door, lower field, both sides", "4:1", [((1, .395, .44), (1, 0, 0), .34, 0)], "both"),
    ("window-front", "front door window, both sides", "4:1", [((.80, 1.090, -.10), (1, .35, 0), .30, 0)], "both"),
    ("pillar", "rear pillar behind the window, both sides", "4:1", [((.80, 1.070, 1.32), (1, .35, .1), .16, 0)], "both"),
    ("spoiler", "roof wing, upper side", "8:1", [((0, 1.6, 1.50), (0, 1, 0), .60, 0)]),
    ("endplate", "side plate of the roof wing, both sides", "4:1", [((.70, 1.325, 1.52), (1, 0, 0), .20, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
