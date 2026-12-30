"""Kestra C4 GT3: a wide coupe racer with two tall nostrils and a twin-turbo straight six. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, wiper

NAME, KEY, SOUND = "Kestra C4 GT3", "kestra-c4-gt3", "sixturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12.5
FZ, RZ = -1.4585, 1.4585
FR, RR = .340, .355
FT, RT = .850, .842
FW, RW = .300, .325
WHEELS = ((FZ, FR, .366, 1.00), (RZ, RR, .382, 1.015))

SCREEN = outline([(-.4, .930), (.35, .926), (.62, .912), (.735, .895), (.715, .950), (.665, 1.040), (.610, 1.130), (.572, 1.182), (.42, 1.212), (-.4, 1.232)], r=.02)
WINDOW = outline([(-.50, .902), (-.30, 1.045), (-.08, 1.165), (.14, 1.215), (.42, 1.226), (.62, 1.214), (1.00, 1.125), (1.32, 1.045), (1.375, 1.010), (1.30, .985), (.95, .948), (.60, .922), (-.10, .905)], r=.022)
PILLARS = [outline([(.555, .7), (.600, .7), (.625, 1.4), (.580, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .32, .86
REAR = outline([(-.4, .90), (.40, .90), (.47, 1.00), (.46, 1.35), (.38, 1.70), (-.4, 1.76)], r=.06)


def shape():
    z = [-2.46, -2.25, -2.05, -1.80, -1.4585, -1.05, -.50, 0, .50, .95, 1.4585, 1.85, 2.15, 2.45]
    lower = lines_body(
        z, (0, .10),
        ([.68, .74, .78, .80, .80, .80, .84, .86, .86, .84, .80, .78, .75, .70], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.90, .95, .975, .985, .985, .955, .935, .930, .935, .960, .985, .97, .94, .90], [.16, .16, .16, .16, .16, .16, .16, .16, .17, .18, .22, .28, .34, .40]),
        ([.90, .945, .970, .985, .998, .945, .918, .912, .920, .955, 1.000, .985, .955, .92], [.27, .28, .30, .34, .38, .36, .34, .34, .36, .40, .45, .48, .50, .52]),
        ([.86, .910, .940, .965, .990, .925, .895, .888, .900, .945, 1.005, .990, .960, .92], [.40, .42, .46, .52, .640, .60, .59, .60, .62, .66, .71, .71, .70, .69]),
        ([.77, .82, .855, .895, .930, .895, .872, .866, .876, .910, .965, .950, .915, .87], [.49, .535, .590, .665, .752, .765, .775, .785, .800, .825, .860, .855, .840, .82]),
        ([.60, .655, .70, .750, .790, .805, .805, .800, .800, .800, .820, .805, .77, .72], [.525, .585, .665, .750, .815, .845, .868, .880, .895, .915, .945, .935, .915, .895]),
        ([.40, .43, .47, .52, .57, .60, .62, .63, .64, .64, .64, .62, .59, .55], [.545, .615, .700, .788, .850, .872, .890, .905, .920, .935, .958, .955, .940, .925]),
        ([.20, .21, .225, .24, .26, .28, .30, .31, .32, .32, .32, .31, .29, .26], [.555, .625, .710, .800, .872, .892, .905, .915, .930, .945, .965, .965, .952, .940]),
        (0, [.555, .625, .705, .797, .876, .900, .912, .92, .932, .946, .967, .969, .956, .943]))
    front = nose_face([(.05, -2.20), (.12, -2.262), (.25, -2.280), (.44, -2.284), (.54, -2.272), (.60, -2.235), (.665, -2.12), (.72, -2.02), (.95, -1.6)], .33, 2.6, 1.0)
    rear = tail_face([(.10, 2.10), (.22, 2.26), (.42, 2.36), (.58, 2.365), (.68, 2.36), (.79, 2.335), (.87, 2.385), (.94, 2.395), (1.05, 2.2)], .17, 2.4, 1.0)
    cabin = cabin_body([
        (-.86, .84, .74, .010, .84, .74), (-.62, 1.000, .715, .018, .86, .800), (-.35, 1.160, .655, .032, .855, .838), (-.10, 1.262, .605, .045, .842, .850), (.15, 1.306, .580, .055, .832, .856),
        (.45, 1.314, .570, .062, .828, .864), (.80, 1.285, .556, .060, .82, .874), (1.15, 1.200, .535, .055, .80, .885), (1.50, 1.088, .500, .042, .74, .88), (1.82, .995, .45, .025, .64, .84), (2.05, .90, .38, .01, .52, .74)],
        front=(.25, .7, .30), rear=(.95, .8, .26), rail=.12, fair=.035)
    press = outline([(-1.10, .20), (-1.10, .50), (-.92, .62), (.10, .655), (.55, .655), (.66, .58), (.60, .42), (.15, .32), (-.42, .27), (-.85, .20)], r=.05)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    back = lambda p: np.clip((p[:, 2] - 1.95) / .15, 0, 1)
    ahead = lambda p: np.clip((-1.62 - p[:, 2]) / .15, 0, 1)
    lid = lambda p: (p[:, 1] > .58) * 1.0
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .014), nose_k=.055, tail_k=.035, cabin_k=.045, marks=[
        hollow(press, SIDE, .030, lambda p: 1 - smooth_step((p[:, 2] - .20) / .70), .085), arch(FZ, FR, .405, .014, .08, flank), arch(RZ, RR, .425, .014, .08, flank),
        # Shoulder crease from the front wing to the rear lamp, a second one low on the door.
        crest([(-.80, .745), (-.40, .765), (.30, .785), (1.0, .815), (1.6, .845)], SIDE, .010, .07, .05, flank, fade=.45),

        # Two folds over the bonnet from the nostrils to the pillars, and one over each wing.
        crest([(.22, -2.18), (.27, -1.90), (.38, -1.45), (.56, -.88)], TOP, .013, .11, .05, lid),
        crest([(.76, -1.95), (.835, -1.65), (.850, -1.30), (.84, -.90)], TOP, .010, .10, .08, lid),
        # Frames of the nostrils stand proud; the bumper falls away below the lamps.
        crest([(.40, .47), (.60, .455), (.80, .450), (1.0, .470)], FRONT, .012, .07, .06, ahead),
        # Edge of the boot lid.
        crest([(-1.2, .925), (.35, .922), (.62, .900), (.88, .845)], FRONT, .018, .035, .03, back)])


LAMP, LAMP_WAY = (.700, .565, -2.14), (.40, .42, -.81)
LAMP_LINE = [(.279, -.011), (.233, .016), (.121, .042), (-.180, .096), (-.260, .110), (-.330, .100), (-.242, -.016), (-.148, -.051), (0, -.064), (.146, -.070), (.243, -.046)]
LAMP_EYES = [(.040, .000, .036), (-.130, .022, .036)]
LAMP_DAY = [[(.175, -.034), (.130, -.052), (.021, -.052), (-.012, .000)], [(-.030, -.012), (-.056, -.036), (-.165, -.040), (-.235, .070)]]
NOSTRIL = [(.022, .535), (.040, .572), (.113, .594), (.262, .592), (.306, .570), (.362, .415), (.316, .258), (.262, .140), (.066, .134), (.022, .190)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.14, 1.4, 2.6), cell)
    s.houses(WHEELS, .62)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .92) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.02), .42)
    front = lambda v, n: (v[:, 2] < -1.70) & (n[:, 2] < .1)
    # Two tall nostrils, a narrow bar of paint between them.
    s.inlet("nostril", outline(NOSTRIL, r=.03), FRONT, front, .080, "MESH", "CARBON_FIBER", lip=.012, lip_material="TRIM_GLOSS")
    s.inlet("low", outline([(.395, .292), (.560, .298), (.592, .173), (.560, .122), (.315, .122), (.345, .205)], r=.012), FRONT, front, .060, "MESH", "CARBON_FIBER")
    s.inlet("duct", outline([(.645, .387), (.692, .434), (.867, .442), (.912, .418), (.905, .233), (.877, .243), (.852, .330), (.808, .352), (.663, .368)], r=.014), FRONT, front, .045, "TRIM_GLOSS", "TRIM_GLOSS", lip=.008, lip_material="CARBON_FIBER")
    s.lines([(outline([(.400, .410), (.492, .414), (.518, .318), (.402, .320)], r=.006), FRONT, front)])
    up = from_above(.4, .25)
    top = lambda v, n: (n[:, 1] > .25) & (v[:, 1] > .50)
    # Rear part of the lid in dark carbon, three slanted fields on the flank and over the roof.
    s.patch("lid_dark", outline([(-.4, -1.52), (.20, -1.52), (.45, -1.34), (.70, -1.12), (.74, -.80), (-.4, -.50)]), TOP, lambda v, n: top(v, n) & (v[:, 1] < .99), "CARBON_FIBER")
    flat = lambda v, n: (v[:, 0] > .45) & (v[:, 1] < 1.02)
    s.patch("field_a", outline([(-.420, .665), (-.260, .905), (.150, .940), (-.150, .665)]), SIDE, flat, "BODYPAINT_SECOND")
    s.patch("field_b", outline([(-.150, .665), (.150, .940), (.640, .960), (.250, .665)]), SIDE, flat, "BODYPAINT_THIRD")
    s.patch("field_c", outline([(.250, .665), (.640, .960), (1.30, .995), (1.42, 1.01), (1.62, 1.00), (1.25, .880), (.800, .700), (.72, .665)]), SIDE, flat, "STRIPE")
    roof = lambda v, n: (v[:, 1] > 1.04) & (n[:, 1] > .15)
    s.patch("roof_a", outline([(-.4, .16), (.2, .20), (.9, .34), (.9, .74), (.2, .56), (-.4, .50)]), TOP, roof, "BODYPAINT_SECOND")
    s.patch("roof_b", outline([(-.4, .50), (.2, .56), (.9, .74), (.9, 1.18), (.2, .98), (-.4, .92)]), TOP, roof, "BODYPAINT_THIRD")
    s.patch("roof_c", outline([(-.4, .92), (.2, .98), (.9, 1.18), (.9, 1.75), (-.4, 1.75)]), TOP, roof, "STRIPE")
    # Air of the coolers leaves through two wedges in the lid.
    s.inlet("vent", outline([(.255, -1.945), (.600, -1.850), (.580, -1.76), (.452, -1.36), (.418, -1.36), (.330, -1.72)], r=.010), TOP, up, .060, "BLACK", "CARBON_FIBER", lip=.008, lip_material="CARBON_FIBER")
    s.inlet("scoop", outline([(.10, -1.02), (.19, -1.02), (.13, -1.10)], r=.006), TOP, up, .025, "BLACK", "CARBON_FIBER", source="lid_dark")
    s.inlet("pad", lambda a, b: np.hypot((a - .495) * .9 + (b + 2.045) * .4, ((b + 2.045) * .9 - (a - .495) * .4) / 1.5) - .036, TOP, up, .012, "BLACK", "TRIM_GLOSS")
    s.lines([(outline([(-.4, -2.10), (.20, -2.105), (.42, -2.02), (.66, -1.86), (.80, -1.60), (.80, -1.10), (.76, -.80)], r=.05, open_end=True), TOP, up)])
    for k in range(11):
        z = -1.72 + .046 * k
        s.inlet("gill%d" % k, outline([(.845, z), (.925, z + .010), (.925, z + .030), (.845, z + .020)], r=.004), TOP, lambda v, n: (v[:, 1] > .66) & (n[:, 1] > .2), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.735, .240), (-.750, .446), (-.750, .690), (-.690, .815), (-.50, .905), (-.2, 1.5), (.50, 1.5), (.605, .916), (.645, .794), (.651, .679), (.622, .505), (.535, .310), (.419, .262), (.188, .236)], r=.04)
    s.gap(["paint", "side", "field_a", "field_b", "field_c"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.18))
    # Deep channel behind the front wheel and the intake before the rear one.
    s.inlet("wake", outline([(-1.075, .640), (-.960, .715), (-.812, .705), (-.800, .40), (-.840, .215), (-.880, .215), (-.965, .480)], r=.012), SIDE, right_side(.6, -.5), .085, "BLACK", "CARBON_FIBER")
    s.inlet("side", outline([(.690, .672), (.830, .692), (.900, .688), (.918, .650), (.850, .455), (.775, .365), (.712, .340)], r=.03), SIDE, right_side(.6, -.5), .055, "MESH", "BODYPAINT")
    flank = right_side(.6, .05)
    s.patch("sill", outline([(-1.10, .02), (-1.07, .318), (-.885, .320), (-.843, .192), (-.160, .212), (.419, .252), (.494, .275), (1.10, .297), (1.12, .02)], r=.01), SIDE, flank, "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(1.79, .56), (1.95, .610), (2.10, .690), (2.20, .760)], open_end=True), SIDE, side), (outline([(1.40, 1.06), (1.90, .985)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.72) & (n[:, 2] > -.75) & (v[:, 0] > 0)
    # Slim lamps drawn round the corner, an L of light in each.
    s.patch("lamp_band", outline([(.500, .842), (.70, .868), (1.05, .872), (1.05, .775), (.86, .738), (.62, .748), (.50, .790)], r=.012), FRONT, lambda v, n: (v[:, 2] > 1.95) & (n[:, 2] > -.75), "TRIM_GLOSS")
    s.take("tail_light", "lamp_band", outline([(.52, .830), (.70, .855), (1.05, .858), (1.05, .832), (.88, .826), (.86, .775), (.62, .772), (.52, .800)], r=.006), FRONT, None, "TAILLIGHT")
    s.inlet("tail", outline([(-.4, .545), (.40, .545), (.46, .50), (.40, .40), (-.4, .39)], r=.02), FRONT, behind, .05, "MESH", "TRIM_GLOSS")
    s.inlet("exit", outline([(.700, .600), (.850, .600), (.870, .42), (.740, .40)], r=.02), FRONT, behind, .06, "BLACK", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .60), (.44, .60), (.56, .655), (.90, .665), (1.1, .56), (1.1, .05), (-.4, .05)], r=.01), FRONT, behind, "CARBON_FIBER")
    s.lines([(outline([(-.4, 1.84), (.50, 1.80), (.60, 1.86), (.64, 2.20), (.62, 2.42)], r=.03, open_end=True), TOP, from_above(.6, .25))])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.420), (.45, -2.400), (.76, -2.310), (.95, -2.150), (1.000, -2.000), (1.000, -1.86)], .078, .016, -1.70))
    half.append(side_plate([(-2.13, .078), (-1.90, .078), (-1.88, .22), (-1.98, .20), (-2.10, .13)], .998, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-2.06, .235, .012), (-1.99, .240, .050), (-1.90, .270, .060), (-1.84, .325, .03)], material="CARBON_FIBER")]
    # Broad crosspiece in each nostril.
    whole.append(sweep([(-.030, -.020), (.030, -.012), (.024, .020), (-.026, .022)], np.array([(x, .415, -2.235 + .10 * abs(x) ** 2.3) for x in np.linspace(-.335, .335, 15)]), "CARBON_FIBER", up=(0, 0, -1), sharp=50))
    half.append(floor_plate([(.985, -1.06), (1.030, -.80), (1.035, .90), (1.02, 1.06), (.70, 1.06), (.70, -1.06)], .100, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(-1.045, .105), (-.84, .105), (-.84, .200), (-.88, .310), (-1.045, .310)], .985, .010, "CARBON_FIBER", .003))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.75, .038), (0, .042))))
    from ..cabin import turned
    from ..fittings import axes_of
    u, v, w = axes_of(LAMP_WAY)
    for a, b, r in LAMP_EYES:
        at = on_surface(field, [np.array(LAMP) + a * u + b * v + .4 * w], -w, 0, 1.2)[0] - .012 * w
        turn = np.column_stack([u, v, w])
        half.append(placed(turned(lathe([(-.030, r * .55), (-.004, r * .86), (.004, r * .92), (.004, r), (-.030, r)], "CHROME", 28, axis=2)), at, turn))
        half.append(placed(turned(lathe([(-.016, r * .74), (-.006, r * .60), (0, r * .30), (.002, 0)], "LIGHT_WHITE", 24, axis=2)), at, turn))
    half += [light_strip(field, LAMP, LAMP_WAY, q, size=.008, deep=.010) for q in LAMP_DAY]
    half += lamp_blocks(field, (.780, .400, -2.12), (.35, 0, -1), [(-.050 + .036 * k, .012 - .034 * j) for j in range(2) for k in range(4)], (.028, .026), deep=.014, r=.006)
    half += mirror_unit((1.030, .915, -.420), (.205, .105, .080), (.80, .850, -.50), shell="CARBON_FIBER", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -.84), (.06, -.24))
    half += pins(field, [(.22, -2.06), (.70, -1.72), (.71, -.96), (.52, 1.92)])
    whole.append(tow_hook((-.455, .365, -2.225)))
    from ..solid import tube
    for x, h in ((-.20, .24), (.10, .13)):
        whole.append(tube([(x, 1.300, .62), (x, 1.300 + h, .68)], [.004, .0015], "TRIM", 6, smooth=False))
    whole.append(block((.28, .034, .20), "CARBON_FIBER", .014, 3, (0, 1.318, .30), rotation(x=1)))
    whole.append(block((.24, .020, .01), "BLACK", .004, 1, (0, 1.318, .198)))
    a, b = tail_floor(1.72, 2.42, .115, .345, .88, (.12, .28, .44, .62, .84))
    half, whole = half + a, whole + b
    half += pipe((.235, .330, 2.34), .050, .14)
    whole.append(block((.05, .10, .02), "TAILLIGHT", .006, 2, (0, .470, 2.36)))
    whole += two_part_wing(.925, 1.235, 2.245, .270, .080, 6, 24)
    half.append(side_plate([(2.215, 1.345), (2.215, 1.195), (2.340, 1.100), (2.460, 1.100), (2.605, 1.250), (2.615, 1.355)], .930, .010, "CARBON_FIBER", .003))
    # Tall swan necks from the boot lid over the front edge of the wing.
    neck = smooth_path([(1.985, .93, 0), (2.030, 1.10, 0), (2.080, 1.24, 0), (2.125, 1.320, 0), (2.205, 1.342, 0), (2.285, 1.322, 0), (2.330, 1.262, 0)], 5)[:, :2]
    from ..field import spline
    wide = spline([(0, .085), (.3, .048), (.6, .030), (1, .022)])(np.linspace(0, 1, len(neck)))
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half.append(side_plate(np.vstack([neck + off, (neck - off)[::-1]]), .50, .012, "CARBON_FIBER", .003))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .195), (RR, RW, .248, RZ, RT, .182), "fork10", dishes=(.050, .060), hub="LOCK")


EYE = (-.350, 1.060, .500)
WHEEL_AT, WHEEL_TILT = (-.350, .862, -.010), 20


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.78, 1.55), "floor": .16, "floor_x": .74, "belt": .925, "tunnel": (.19, .44), "hip": (-.350, .315, .460), "back": 1.00, "recline": 27,
        "dash": [(-.80, .880), (-.41, .935), (-.27, .928), (-.232, .898), (-.242, .82), (-.29, .765), (-.36, .71), (-.80, .69)], "dash_width": .77, "pod": (.940, -.232, .160, .085),
        "panel": (.02, .730, -.202, .270, .190, -8, 34), "hoop": .88, "roof_cross": False, "roof": 1.215, "rail": .520, "pillar": [(.735, .925, -.56), (.700, 1.010, -.41), (.645, 1.110, -.24), (.590, 1.190, -.08), (.555, 1.232, .08)],
        "pedals": (.30, -.63), "mirror": ((0, 1.160, .040), (.24, .058), (6, -14)), "switches": ["SWITCH_GREEN", "SWITCH_RED", "LABEL_WHITE", "SWITCH_YELLOW", "SWITCH_BLUE", "SWITCH"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "320/710-18  SLICK", (240, 240, 236)), "drilled": False, "badge": textures.badge("KESTRA", "K", (20, 22, 26), (236, 238, 240), shape="round"), "script": textures.script("KESTRA C4 GT3", (225, 227, 230))}
LOOK = {"BODYPAINT": ((.80, .81, .82), 0, .20), "BODYPAINT_SECOND": ((.015, .42, .52), .1, .22), "BODYPAINT_THIRD": ((.020, .035, .22), .1, .22), "STRIPE": ((.86, .085, .020), 0, .25), "RIM": ((.028, .028, .03), .7, .32), "LOCK": ((.02, .42, .55), .6, .3), "CAGE": ((.20, .21, .22), .3, .4), "CAGE_WHITE": ((.10, .10, .105), 0, .7), "CALIPER": ((.80, .17, .01), .1, .3), "BELT": ((.02, .05, .26), 0, .75), "STITCH": ((.86, .10, .03), 0, .8)}

# Long and wide with the engine far back in its bay: steady over bumps and in fast corners, a little slow to change direction, and the turbo six pulls from low down.
PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.25, rear_wheel_inertia=1.48, mass=1350, front_share=.492, cg_height=.415,
    body_inertia=[2010, 2150, 510], collision_size=[2.00, .60, 4.80], spring=[158000, 158000, 122000, 122000], damper=[9100, 9100, 7900, 7900], arb=[52000, 24000], static_camber=[-3.4, -2.3], camber_gain=[-18, -14], roll_center=[.035, .068], torsional_stiffness=35000, unsprung_mass=[32, 36],
    gears=[2.75, 2.05, 1.63, 1.35, 1.14, .98], final_drive=3.62, efficiency=.92, upshift_time=.05, downshift_time=.055, engine_inertia=.135, idle_rpm=1150, redline_rpm=7100, rpm_points=[1000, 2000, 2700, 3500, 4500, 5400, 6200, 6800, 7100, 7500], torque_points=[310, 500, 660, 700, 700, 680, 610, 545, 500, 360],
    clutch_capacity=1050, engine_pumping_nm=52, drive="RWD", diff_power=.40, diff_coast=.34, diff_preload=90,
    brake_total=14500, brake_front=.605, asphalt_mu=1.545, curb_mu=1.17, load_sensitivity=.110, reference_load=3420, front_lat_grip=1.015, rear_lat_grip=1.045, rear_long_grip=1.13, axle_peak_slip=[.108, .108], axle_slide=[.93, .935], peak_slip_ratio=.110, front_relaxation=.215, rear_relaxation=.23,
    steering_lock_deg=32, aero_body_area=1.10, aero_front_area=1.42, aero_rear_area=1.90, aero_side_area=1.62)

EMBLEMS = [("BADGE_DECAL", (0, .672, -2.30), (0, .8, -.6), .070, 0), ("SCRIPT_DECAL", (0, .700, 2.6), (0, .1, 1), .34, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.170, -.10, .86), lid=(.80, -1.80, .30), lid2=(.95, -1.12, .60), nose=(.52, -2.4, .001), nose_way=(0, .5, -.86), mouth=(.215, -2.42, .001), bumper=(.42, -2.1, -2.2, .001), arch=(.95, .60, -1.72, .001), behind=(.95, .740, -.72, .001), behind2=(.95, .50, -.60, .001),
    number=(.480, -.440, .27), door=(.450, .16, .54), top=(.790, -.10, .001), low=(.320, -.20, .40), skirt=(.165, .10, .60), window=(1.08, .92, .18, -13), roof=(1.33, .85, .40), rail=(.590, 1.150, .22, .001), flank=(.60, .84, .001), flank2=(.80, .90, .001), haunch=(.93, .93, 1.4585, .28), corner=(.60, 1.94, .18),
    glass=(1.16, 1.18, .56), deck=(1.0, 2.0, .60), deck_shape="8:1", tail=(.825, 2.6, .56), plate=(.640, 2.6, .40), plate_shape="8:1", tail_side=(.44, .80, 2.6, .20), wing=(1.28, 2.38, .60), flap=(1.29, 2.53, .58), endplate=(.93, 1.235, 2.40, .30), mirror=(1.030, .915, -.49, .11)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lid-side", "bonnet over the front wheel, both sides", "4:1", [((.72, 1.0, -1.40), (.1, 1, -.1), .24, 90)], "both"),
    ("chin", "front bumper beside the nostrils, both sides", "1:1", [((.445, .365, -2.6), (.1, 0, -1), .070, 0)], "both"),
    ("cheek", "front bumper under the duct, both sides", "4:1", [((.715, .300, -2.6), (.45, .1, -1), .13, 0)], "both"),
    ("bumper-side", "front bumper before the wheel, both sides", "1:1", [((1.2, .42, -1.95), (1, 0, -.25), .11, 0)], "both"),
    ("shoulder", "top of the rear wing, both sides", "4:1", [((.72, 1.2, 1.60), (.1, 1, 0), .24, 90)], "both"),
    ("roof-front", "roof before the coloured fields", "8:1", [((0, 1.5, .10), (0, 1, -.1), .001, 0)]),
    ("flank-back", "rear wing behind the intake, both sides", "1:1", [((1.2, .56, 1.02), (1, 0, 0), .11, 0)], "both"),
    ("rear-quarter", "rear wing behind the wheel, both sides", "1:1", [((1.2, .74, 1.90), (1, .1, .1), .11, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
