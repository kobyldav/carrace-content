"""Harlan 67: long-bonnet fastback coupe with a big cast-iron V8, chrome bumpers and a wooden wheel. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Harlan 67", "harlan-67", "v8"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 21.0
FZ, RZ = -1.3715, 1.3715
FR = RR = .335
FT, RT = .755, .755
FW, RW = .205, .205
WHEELS = ((FZ, FR, .366, .97), (RZ, RR, .362, .97))

SCREEN = outline([(-.4, .972), (.45, .965), (.72, .950), (.790, .960), (.755, 1.035), (.690, 1.145), (.632, 1.236), (.600, 1.274), (.56, 1.290), (-.4, 1.310)], r=.018)
WINDOW = outline([(-.600, .935), (-.44, 1.040), (-.27, 1.170), (-.190, 1.228), (-.10, 1.250), (.45, 1.250), (.610, 1.232), (.665, 1.180), (.700, 1.02), (.690, .965), (.30, .942)], r=.016)
PILLARS = [outline([(-.395, .8), (-.370, .8), (-.370, 1.4), (-.395, 1.4)]), outline([(.545, .8), (.570, .8), (.570, 1.4), (.545, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .28, .93
REAR = outline([(-.4, .82), (.38, .84), (.46, .92), (.49, 1.40), (.505, 1.98), (.46, 2.06), (-.4, 2.10)], r=.04)


def shape():
    z = [-2.45, -2.20, -2.05, -1.75, -1.3715, -.95, -.45, .10, .55, .95, 1.3715, 1.80, 2.15, 2.60]
    lower = lines_body(
        z, (0, .22),
        ([0.619, 0.681, 0.722, 0.743, 0.743, 0.764, 0.784, 0.784, 0.784, 0.784, 0.764, 0.743, 0.722, 0.681], [.32, .31, .29, .26, .22, .22, .22, .22, .22, .22, .23, .26, .30, .34]),
        ([0.764, 0.815, 0.846, 0.862, 0.872, 0.862, 0.857, 0.857, 0.862, 0.872, 0.882, 0.877, 0.862, 0.826], [.36, .35, .33, .30, .27, .265, .265, .265, .265, .27, .28, .31, .35, .39]),
        ([0.805, 0.857, 0.882, 0.903, 0.916, 0.903, 0.896, 0.896, 0.903, 0.918, 0.927, 0.918, 0.900, 0.867], [.44, .44, .44, .45, .46, .46, .46, .46, .46, .48, .50, .50, .51, .53]),
        ([0.820, 0.869, 0.894, 0.913, 0.927, 0.921, 0.915, 0.915, 0.920, 0.932, 0.939, 0.929, 0.910, 0.877], [.68, .68, .685, .70, .725, .742, .752, .762, .775, .792, .80, .79, .77, .75]),
        ([0.759, 0.810, 0.838, 0.859, 0.875, 0.872, 0.867, 0.865, 0.869, 0.879, 0.883, 0.869, 0.846, 0.815], [.765, .775, .795, .830, .865, .885, .897, .904, .914, .942, .962, .950, .925, .90]),
        ([0.676, 0.722, 0.748, 0.769, 0.784, 0.784, 0.779, 0.776, 0.779, 0.789, 0.793, 0.776, 0.753, 0.722], [.790, .805, .830, .868, .900, .915, .922, .928, .940, .972, .992, .980, .955, .93]),
        ([0.475, 0.495, 0.506, 0.526, 0.547, 0.568, 0.578, 0.588, 0.588, 0.588, 0.588, 0.578, 0.557, 0.537], [.785, .805, .838, .880, .915, .932, .938, .940, .95, .982, 1.000, .990, .965, .94]),
        ([0.237, 0.237, 0.243, 0.248, 0.268, 0.289, 0.310, 0.320, 0.330, 0.330, 0.330, 0.320, 0.310, 0.289], [.790, .812, .850, .896, .934, .950, .950, .950, .955, .983, 1.002, .994, .968, .942]),
        (0, [.790, .812, .849, .894, .932, .948, .950, .950, .955, .983, 1.002, .995, .969, .943]))
    front = nose_face([(.31, -1.92), (.36, -1.990), (.42, -2.012), (.50, -2.030), (.57, -2.060), (.70, -2.125), (.775, -2.155), (.80, -2.145), (.86, -2.01)], .06, 2.6, .90)
    rear = tail_face([(.25, 2.10), (.35, 2.23), (.46, 2.33), (.56, 2.385), (.66, 2.405), (.78, 2.425), (.88, 2.450), (.93, 2.440), (1.02, 2.28)], .10, 3.0, .90)
    cabin = cabin_body([
        (-1.000, 0.863, 0.816, 0.010, 0.905, 0.790), (-0.740, 0.968, 0.785, 0.014, 0.905, 0.838), (-0.520, 1.130, 0.724, 0.024, 0.902, 0.877), (-0.220, 1.312, 0.637, 0.040, 0.898, 0.882), (0.050, 1.362, 0.607, 0.050, 0.895, 0.888),
        (0.400, 1.365, 0.600, 0.055, 0.892, 0.893), (0.800, 1.332, 0.590, 0.055, 0.890, 0.900), (1.200, 1.262, 0.573, 0.050, 0.885, 0.903), (1.600, 1.153, 0.557, 0.040, 0.860, 0.890), (2.000, 1.047, 0.541, 0.030, 0.800, 0.867), (2.250, 0.938, 0.520, 0.020, 0.700, 0.826)],
        front=(.18, .7, .20), rear=(1.1, .7, .18), rail=.30, crown=2.6, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .60) * 1.0
    scoop = outline([(.10, .455), (.62, .500), (.80, .505), (.80, .765), (.45, .742), (.05, .720), (-.30, .70), (-.30, .45)], r=.04)
    cove = outline([(-.4, .610), (.72, .625), (.74, .855), (-.4, .850)], r=.03)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.012, .010), nose_k=.030, tail_k=.022, cabin_k=.030, marks=[
        arch(FZ, FR, .392, .009, .05, flank), arch(RZ, RR, .388, .014, .05, flank),
        # Upper crease from the lamp to the scoop, lower one that rises into it.
        crest([(-2.1, .690), (-1.37, .725), (-.45, .752), (.55, .775), (.80, .785)], SIDE, .008, .10, .025, flank),
        crest([(-.55, .425), (-.10, .455), (.45, .492), (.66, .505)], SIDE, .014, .05, .03, flank, fade=.35),
        hollow(scoop, SIDE, .022, lambda p: smooth_step((p[:, 2] + .30) / .95) * (p[:, 2] < .80), .035, .5),
        # Hips over the rear wheels that run into the edge of the tail.
        crest([(.70, .93), (1.05, 1.005), (1.5, 1.012), (2.3, .955)], SIDE, .012, .08, .04, lambda p: flank(p) * smooth_step((p[:, 2] - .70) / .3)),
        # Power dome of the bonnet with a fold on each side.
        crest([(.22, -2.12), (.235, -1.75), (.27, -1.30), (.31, -.85)], TOP, .010, .10, .030, top),
        hollow(cove, FRONT, .030, lambda p: (p[:, 2] > 2.0) * 1.0, .035, -.4)])


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.0, 1.42, 2.62), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .98) & (n[:, 1] > .2) & (v[:, 0] < .60))
    front = lambda v, n: (v[:, 2] < -1.70) & (n[:, 2] < .15)
    side = right_side(.5, .1)
    up = from_above(.5, .25)
    # Deep six-sided grille between two lamp pods, a pair of slots on the slope beside it.
    s.inlet("grille", outline([(-.4, .776), (.430, .762), (.500, .690), (.462, .610), (-.4, .612)], r=.012), FRONT, front, .060, "MESH", "TRIM_GLOSS")
    s.inlet("bucket", lambda a, b: np.hypot(a - .735, b - .688) - .092, FRONT, front, .045, "TRIM", "BODYPAINT")
    for k in range(2):
        s.inlet("slot%d" % k, outline([(.545, .722 - .040 * k), (.610, .726 - .040 * k), (.612, .708 - .040 * k), (.540, .704 - .040 * k)], r=.004), FRONT, front, .018, "BLACK", "BODYPAINT")
    s.patch("belly", outline([(-2.4, .05), (-2.4, .42), (2.7, .42), (2.7, .05)]), SIDE, lambda v, n: n[:, 1] < -.55, "TRIM")
    s.inlet("chin", outline([(-.4, .452), (.215, .452), (.240, .405), (-.4, .400)], r=.008), FRONT, front, .050, "BLACK", "TRIM")
    s.patch("blink", outline([(.560, .438), (.690, .438), (.690, .384), (.560, .384)], r=.012), FRONT, front, "LENS_WHITE")
    s.lines([(outline([(-.4, -2.142), (.50, -2.130), (.645, -2.085), (.735, -1.98), (.775, -1.70), (.785, -1.30), (.775, -.86)], open_end=True, r=.03), TOP, lambda v, n: up(v, n) & (v[:, 1] > .70))])
    s.inlet("scuttle", outline([(-.4, -.905), (.62, -.835), (.63, -.800), (-.4, -.862)], r=.006), TOP, up, .025, "BLACK", "TRIM_GLOSS")
    # Small forward-pointing pockets in the folds of the bonnet.
    s.inlet("dart", outline([(.205, -1.80), (.330, -1.615), (.232, -1.615)], r=.004), TOP, up, .014, "TRIM", "BODYPAINT")
    wall = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .950)
    door = outline([(-.700, .300), (-.735, .50), (-.735, .76), (-.690, .90), (-.40, 1.6), (.60, 1.6), (.520, .93), (.480, .77), (.436, .50), (.430, .300)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=wall)
    # Twin intakes behind the door.
    s.inlet("scoop_up", outline([(.535, .746), (.700, .760), (.660, .640), (.535, .634)], r=.008), SIDE, side, .032, "BLACK", "BODYPAINT", lip=.006, lip_material="BODYPAINT")
    s.inlet("scoop_low", outline([(.530, .612), (.650, .616), (.615, .512), (.515, .502)], r=.008), SIDE, side, .030, "BLACK", "BODYPAINT", lip=.006, lip_material="BODYPAINT")
    pillar = lambda v, n: (v[:, 0] > .4) & (v[:, 1] > .98) & (n[:, 0] > .1)
    for k in range(9):
        z = .790 + .034 * k
        s.inlet("louvre%d" % k, outline([(z, 1.040 + .002 * k), (z + .018, 1.041 + .002 * k), (z + .018, 1.196 - .0145 * k), (z, 1.200 - .0145 * k)], r=.004), SIDE, pillar, .016, "BLACK", "BODYPAINT")
    s.patch("sill", outline([(-1.04, .05), (-1.0, .300), (.84, .372), (1.02, .372), (1.02, .05)]), SIDE, lambda v, n: (v[:, 0] > .4) & (v[:, 1] > .24), "SATIN_TRIM")
    behind = lambda v, n: (v[:, 2] > 1.95) & (n[:, 2] > .05)
    # Three upright lamps on each side of the hollow tail.
    for k in range(3):
        x = .470 + .092 * k
        lens = outline([(x, .820), (x + .074, .820), (x + .074, .660), (x, .660)], r=.010)
        s.patch("frame%d" % k, lens, FRONT, behind, "CHROME")
        s.take("tail_light%d" % k, "frame%d" % k, lens, FRONT, None, "TAILLIGHT", grow=-.009)
    s.lines([(outline([(-.4, .636), (.68, .640), (.705, .66), (.735, .86), (.70, .98)], open_end=True, r=.02), FRONT, lambda v, n: (v[:, 2] > 2.0) & (n[:, 2] > .3)), (outline([(-.4, 2.13), (.60, 2.11), (.72, 2.30)], open_end=True, r=.04), TOP, from_above(.8, .3))])
    s.patch("under", outline([(-.4, .345), (.98, .345), (.98, .05), (-.4, .05)], r=.01), FRONT, lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > -.1), "TRIM")
    return s


def fittings(field):
    from ..cabin import turned
    from ..solid import tube
    half, whole = [], []
    at = lambda points, way, lift=0, far=1.2: on_surface(field, points, way, 0, far) - np.array(way, float) * lift
    # Bright bars across the grille, a badge on a block and two lamps on the main bar.
    xs = np.linspace(-.450, .450, 13)
    for y in np.linspace(.632, .756, 9):
        lim = np.interp(y, [.61, .69, .765], [.452, .488, .425])
        q = at([(x * lim / .450, y, -2.8) for x in xs], (0, 0, 1)) + [0, 0, .026]
        whole.append(sweep([(-.0035, -.008), (.0035, -.008), (.003, .006), (-.003, .006)], q, "SATIN_TRIM", up=(0, 0, -1), sharp=50))
    z = float(at([(0, .69, -2.8)], (0, 0, 1))[0][2])
    whole.append(block((.70, .020, .022), "CHROME", .006, 2, (0, .692, z + .016)))
    whole.append(block((.215, .096, .026), "CHROME", .010, 3, (0, .692, z + .006)))
    whole.append(block((.185, .070, .010), "BLACK", .008, 2, (0, .692, z - .006)))
    rim = [(-.4, .776), (.430, .762), (.500, .690), (.462, .610), (0, .612)]
    q = at([(x, y, -2.8) for x, y in ((0, .776), (.22, .772), (.425, .762), (.462, .726), (.497, .690), (.480, .650), (.460, .614), (.22, .610), (0, .610))], (0, 0, 1), .002)
    half.append(sweep([(-.005, -.006), (.005, -.006), (.004, .006), (-.004, .006)], q, "CHROME", up=(0, 0, -1), sharp=50))
    def lamp(x, y, z, r, tilt):
        yaw = rotation(y=180 - tilt)
        out = lamp_unit((x, y, z), (np.sin(np.radians(tilt)), 0, -1), r * .84)
        out.append(placed(turned(lathe([(-.05, r * .98), (.000, r), (.006, r * .97), (.004, r * .88), (-.004, r * .84)], "CHROME", 32, axis=2)), (x, y, z), yaw))
        out.append(placed(turned(lathe([(-.052, .001), (-.050, r * .95), (-.010, r * .98)], "TRIM_GLOSS", 28, axis=2)), (x, y, z), yaw))
        return out
    half += lamp(.345, .690, z - .004, .062, 0)
    zl = float(at([(.735, .80, -2.8)], (0, 0, 1))[0][2])
    half += lamp(.735, .688, zl + .010, .084, 3)
    # Chrome bumpers that follow the body and turn round the corners.
    def bumper(y, xs, front, reach):
        path = []
        for x in xs:
            q = at([(x, y, -2.9 if front else 3.0)], (0, 0, 1 if front else -1), .040, 1.6)[0]
            path.append(q)
        q = np.array(path)
        ends = at([(1.3, y, zz) for zz in reach], (-1, 0, 0), .022, .8)
        return np.vstack([q, ends])
    shape_ = [(-.046, -.022), (-.030, -.006), (-.012, .004), (.010, .005), (.030, -.004), (.044, -.022), (.036, -.028), (-.038, -.028)]
    for y, front, reach in ((.526, True, (-1.99, -1.90, -1.83)), (.560, False, (2.26, 2.16, 2.06))):
        q = bumper(y, (0, .12, .25, .40, .55, .68, .78, .845), front, reach)
        full = np.vstack([q[:0:-1] * [-1, 1, 1], q])
        full = smooth_path([tuple(p) for p in full], 3)
        whole.append(sweep([(a * 1.18, b * 1.1) for a, b in shape_], full, "CHROME", up=(0, 1, 0), sharp=40))
    zb = float(at([(.27, .43, -2.8)], (0, 0, 1))[0][2])
    half.append(tube([(.285, .500, zb - .050), (.283, .455, zb - .044), (.272, .405, zb - .020), (.262, .365, zb + .012)], .013, "CHROME", 10))
    whole.append(block((.30, .10, .006), "LABEL_WHITE", .003, 1, (0, .425, zb - .012)))
    # Bars in the intakes behind the door.
    for y0, y1, a, b, n in ((.655, .735, .545, .665, 3), (.530, .596, .530, .622, 3)):
        for k, y in enumerate(np.linspace(y0, y1, n)):
            q = at([(1.3, y, zz) for zz in np.linspace(a, b + .010 * k, 4)], (-1, 0, 0), -.012)
            half.append(sweep([(-.005, -.010), (.005, -.010), (.004, .004), (-.004, .004)], q, "TRIM_GLOSS", up=(0, 1, 0), sharp=40))
    # Bright frame around the side window and along the edge of the bonnet.
    ring = [(-.640, .925), (-.44, 1.052), (-.27, 1.184), (-.190, 1.240), (-.10, 1.262), (.18, 1.263), (.45, 1.262), (.618, 1.243), (.676, 1.184), (.713, 1.02), (.702, .955), (.30, .931), (-.20, .927), (-.640, .925)]
    q = at([(1.3, y, zz) for zz, y in ring], (-1, 0, 0), .003, 1.0)
    half.append(sweep([(-.006, -.005), (.006, -.005), (.004, .005), (-.004, .005)], q, "CHROME", up=(0, 1, 0), sharp=50))
    half += mirror_unit((.955, 1.010, -.400), (.140, .085, .050), (.845, .925, -.42), shell="CHROME", arm="CHROME", toe=8)
    half += handle(field, .395, .868, material="CHROME", length=.13)
    whole += wiper(field, (-.40, -.79), (.10, -.60), material="SATIN_TRIM") + wiper(field, (.14, -.79), (.60, -.54), material="SATIN_TRIM")
    # Round fuel filler in the middle of the tail, plate, tail pipes in pairs.
    zt = float(at([(0, .74, 3.0)], (0, 0, -1))[0][2])
    whole.append(placed(turned(lathe([(-.02, .078), (.012, .078), (.020, .070), (.022, .052), (.016, .048), (.018, .001)], "CHROME", 36, axis=2)), (0, .740, zt)))
    zp = float(at([(0, .44, 3.0)], (0, 0, -1))[0][2])
    whole.append(block((.31, .10, .006), "LABEL_WHITE", .003, 1, (0, .440, zp + .010)))
    for x in (.440, .515):
        half += pipe((x, .285, 2.300), .030, .24, material="CHROME")
    half.append(block((.110, .036, .012), "LENS_WHITE", .006, 2, (.36, .440, float(at([(.36, .44, 3.0)], (0, 0, -1))[0][2]) + .006)))
    # Long aerial on the front wing.
    q = at([(-.70, 1.3, -1.02)], (0, -1, 0))[0]
    whole.append(tube([tuple(q), tuple(q + [0, .02, 0]), tuple(q + [0, .62, .02])], [.010, .003, .0015], "CHROME", 6, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .195, FZ, FT, .140), (RR, RW, .195, RZ, RT, .135), "five", lock=False, bolts_n=5, dishes=(.040, .044), caliper_material="CALIPER")


EYE = (-.355, 1.105, .185)
WHEEL_AT, WHEEL_TILT = (-.355, .868, -.285), 22


def cockpit(field):
    z, y = -.190, -.040
    dash = [(-.62, .955), (-.52, .965), (-.37, .968), (-.330, .945), (-.330, .885), (-.348, .860), (-.352, .80), (-.40, .78), (-.42, .71), (-.48, .67), (-.62, .67)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.92, 1.22), "floor": .22, "floor_x": .74, "belt": .925, "tunnel": (.125, .420), "back": 1.05, "face": -.34 + z,
        "pillar": [(.785, .960, -.68), (.730, 1.045, -.55), (.660, 1.155, -.38), (.605, 1.235, -.24), (.580, 1.270, -.15)], "pedals": (.34, -.78),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .77,
        "cluster": (.930 + y, -.345 + z, .440, .118), "dials": [(-.080, -.006, .052, "GAUGE_SPEED", "speed", 220, 240), (.036, -.006, .052, "GAUGE_FACE", "rpm", 8000, 240), (-.175, .018, .027, "GAUGE_SMALL", None), (-.022, .038, .018, "GAUGE_SMALL", None), (.125, .018, .027, "GAUGE_SMALL", None)], "lcd": (.182, -.010, .044, .034), "ring": "CHROME", "cowl_power": 3.0,
        "vents": [(-.62, .905 + y, -.320 + z, .076, 0), (.62, .905 + y, -.320 + z, .076, 0)], "vent_ring": "CHROME",
        "keys": (0, .752 + y, -.396 + z, 5, .034, 18), "knobs": [(-.060, .905 + y, -.322 + z, .013, 8), (0, .905 + y, -.322 + z, .013, 8), (.060, .905 + y, -.322 + z, .013, 8)],
        "strip": [(.882 + y, .050, "SATIN_TRIM")], "strip_x": (.10, .60), "strip_z": -.334 + z,
        "console": [(-.62, .600), (-.48, .540), (-.28, .500), (.02, .490), (.24, .490)], "shifter": (-.265, "ball"), "controls": [(-.130, -.03, "button"), (-.130, .03, "knob")], "console_trim": "CHROME", "brake_lever": None,
        "hip": (-.355, .400, .185), "racing_seats": False, "seat_back": "SEAT_ACCENT", "cloth": "SEAT_ACCENT", "cloth_edge": "SEAT_ACCENT", "seat_width": .25, "bench": (.420, .84), "door_cloth": "SEAT_ACCENT", "door": (-.62, .34), "pillar_z": .54, "visor": (1.272, -.060, 8), "mirror": ((0, 1.200, -.170), (.21, .048), (6, -14), (0, .05, -.02)),
        "wheel": "round", "wheel_radius": .192, "grip": "WOOD", "wheel_keys": [], "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "205/70 R15  205/70 R15"), "gauge": textures.dial(8000, 1000, 250, 6000, "RPM x100", digits=100, name="V8"), "gauge_speed": textures.dial(220, 20, 10, None, "km/h"), "gauge_small": textures.dial(4, 1, .5, None, "", size=256, sweep=140), "badge": textures.badge("HARLAN", "H", (20, 22, 28), (222, 224, 230)), "script": textures.script("HARLAN 67", (214, 216, 220), (512, 64))}
LOOK = {"BODYPAINT": ((.006, .068, .040), .45, .16), "RIM": ((.40, .40, .41), .85, .26), "STRIPE": ((.10, .10, .10), 0, .5), "CALIPER": ((.10, .10, .11), .5, .5), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.30, .30, .30), 0, .8), "SEAT_ACCENT": ((.030, .028, .027), 0, .55), "SATIN_TRIM": ((.52, .52, .53), .9, .34), "WOOD": ((.21, .075, .022), 0, .35)}

# A heavy iron engine over the front wheels, a live axle on soft leaf springs and narrow tall tyres: it leans, pushes at first and then lets the tail go in a long slow slide on the throttle.
PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.05, rear_wheel_inertia=1.12, mass=1530, front_share=.565, cg_height=.530,
    body_inertia=[2260, 2380, 530], collision_size=[1.78, .66, 4.50], spring=[31000, 31000, 25000, 25000], damper=[2700, 2700, 2300, 2300], arb=[21000, 5000], static_camber=[-.5, 0], camber_gain=[-9, 0], roll_center=[.05, .27], torsional_stiffness=6500, unsprung_mass=[42, 58],
    gears=[2.32, 1.69, 1.29, 1.00], final_drive=3.25, efficiency=.87, upshift_time=.32, downshift_time=.34, engine_inertia=.26, idle_rpm=750, redline_rpm=5800, rpm_points=[750, 1500, 2300, 3200, 4000, 4600, 5200, 5700, 6100], torque_points=[330, 440, 520, 555, 520, 475, 405, 330, 230],
    clutch_capacity=900, engine_pumping_nm=62, drive="RWD", diff_power=.42, diff_coast=.25, diff_preload=60,
    brake_total=11200, brake_front=.66, asphalt_mu=.985, curb_mu=.90, load_sensitivity=.085, reference_load=3750, front_lat_grip=.985, rear_lat_grip=1.03, rear_long_grip=1.03, axle_peak_slip=[.155, .160], axle_slide=[.955, .965], peak_slip_ratio=.145, front_relaxation=.36, rear_relaxation=.37,
    steering_lock_deg=36, aero_body_area=.92, aero_front_area=-.06, aero_rear_area=-.02, aero_side_area=1.95)

EMBLEMS = [("BADGE_DECAL", (0, .692, -2.45), (0, 0, -1), .070, 0), ("SCRIPT_DECAL", (-1.2, .470, -.86), (-1, 0, 0), .20, 0), ("SCRIPT_DECAL", (1.2, .470, -.86), (1, 0, 0), .20, 0), ("BADGE_DECAL", (0, .740, 2.8), (0, 0, 1), .074, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.268, -.20, .92), lid=(.92, -1.62, .30), lid2=(.96, -1.18, .44), nose=(.330, -2.3, .001), nose_way=(0, .1, -1), mouth=(.340, -2.3, .001), bumper=(.60, .345, -2.0, .001), arch=(.86, .86, -1.3715, .22), behind=(.90, .640, -.86, .16), behind2=(.90, .39, -.86, .001),
    number=(.630, -.52, .24), door=(.640, .02, .52), top=(.840, -.22, .44), low=(.425, -.14, .54), skirt=(.300, 0, .001), window=(1.130, .18, .26, 0), roof=(1.36, .32, .50), rail=(.600, 1.300, .28, .50), flank=(.560, .86, .001), flank2=(.90, .82, .20), haunch=(.89, .93, 1.45, .40), corner=(.660, 1.98, .30),
    glass=(1.250, 1.35, .60), deck=(.99, 2.25, .60), tail=(.480, 2.6, .001), plate=(.442, 2.6, .27), tail_side=(.60, .470, 2.6, .18), wing=(1.36, 2.05, .001), endplate=(.70, 1.190, 2.11, .001), mirror=(.955, 1.010, -.430, .08)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lid-front", "front of the bonnet, both sides", "4:1", [((.42, .95, -1.95), (0, 1, -.2), .22, 0)], "both"),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.56, .98, -1.30), (.1, 1, -.05), .26, 90)], "both"),
    ("bumper-side", "front wing before the wheel, both sides", "1:1", [((1.2, .640, -1.88), (1, 0, -.2), .12, 0)], "both"),
    ("corner-low", "rear wing behind the wheel, second row, both sides", "4:1", [((1.2, .560, 1.96), (1, 0, .1), .24, 0)], "both"),
    ("pillar", "rear pillar behind the louvres, both sides", "4:1", [((1.0, 1.070, 1.28), (1, .7, 0), .001, 0)], "both"),
    ("roof-front", "roof over the windscreen, both sides", "1:1", [((.34, 1.6, .02), (0, 1, 0), .16, 0)], "both"),
    ("valance", "front valance, outer corner, both sides", "4:1", [((.40, .36, -2.6), (0, 0, -1), .16, 0)], "both"),
    ("wing-low", "front wing behind the wheel, low, both sides", "4:1", [((1.2, .380, -.86), (1, 0, 0), .16, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
