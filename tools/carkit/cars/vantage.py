"""Ashcombe V8 GT3: a short-tailed front-engined racer with a wide low mouth and a twin-turbo V8. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Ashcombe V8 GT3", "ashcombe-v8-gt3", "v8turbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12.0
FZ, RZ = -1.352, 1.352
FR, RR = .340, .355
FT, RT = .835, .825
FW, RW = .300, .325
WHEELS = ((FZ, FR, .366, 1.00), (RZ, RR, .380, 1.015))

SCREEN = outline([(-.4, .872), (.35, .870), (.64, .862), (.758, .850), (.735, .910), (.685, 1.005), (.630, 1.095), (.592, 1.138), (.42, 1.165), (-.4, 1.180)], r=.02)
WINDOW = outline([(-.47, .868), (-.28, .985), (-.08, 1.083), (.14, 1.134), (.42, 1.136), (.72, 1.078), (.96, .990), (1.00, .960), (.85, .925), (.45, .892), (-.10, .872)], r=.022)
PILLARS = [outline([(.60, .7), (.64, .7), (.54, 1.4), (.50, 1.4)])]
SCREEN_BACK, SCREEN_LOW = .32, .80
REAR = outline([(-.4, .80), (.38, .82), (.45, .90), (.45, 1.30), (.38, 1.47), (-.4, 1.53)], r=.06)


def shape():
    z = [-2.44, -2.25, -2.05, -1.72, -1.352, -.97, -.50, 0, .50, .90, 1.352, 1.75, 2.05, 2.34]
    lower = lines_body(
        z, (0, .10),
        ([.62, .70, .76, .80, .80, .80, .84, .86, .86, .84, .80, .78, .75, .70], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.84, .90, .945, .965, .965, .945, .940, .940, .940, .955, .975, .96, .93, .89], [.16, .16, .16, .16, .16, .16, .15, .15, .16, .18, .22, .28, .34, .40]),
        ([.83, .89, .935, .965, .978, .930, .915, .912, .920, .950, .985, .975, .94, .89], [.28, .30, .32, .35, .38, .35, .32, .32, .34, .38, .44, .48, .50, .52]),
        ([.80, .86, .905, .950, .972, .905, .872, .868, .885, .935, .985, .978, .94, .89], [.38, .40, .43, .51, .625, .57, .55, .55, .57, .62, .68, .69, .69, .69]),
        ([.70, .765, .82, .880, .915, .885, .858, .850, .862, .902, .935, .920, .875, .82], [.47, .505, .565, .660, .748, .742, .735, .740, .755, .785, .815, .805, .785, .77]),
        ([.56, .62, .67, .725, .765, .775, .775, .775, .778, .785, .795, .775, .73, .67], [.51, .56, .640, .745, .818, .828, .826, .836, .848, .868, .885, .868, .845, .825]),
        ([.38, .41, .45, .50, .54, .58, .60, .61, .62, .62, .62, .59, .55, .50], [.54, .59, .670, .768, .826, .836, .842, .860, .875, .888, .900, .895, .882, .87]),
        ([.20, .21, .225, .24, .26, .28, .30, .31, .32, .32, .32, .31, .29, .26], [.555, .610, .690, .790, .846, .850, .850, .865, .885, .895, .910, .910, .900, .89]),
        (0, [.56, .616, .697, .796, .852, .854, .853, .87, .886, .896, .912, .914, .905, .895]))
    front = nose_face([(.05, -2.10), (.12, -2.18), (.25, -2.215), (.40, -2.220), (.50, -2.20), (.58, -2.15), (.65, -2.07), (.72, -1.96), (.95, -1.5)], .28, 2.3, .95)
    rear = tail_face([(.10, 1.88), (.25, 1.98), (.42, 2.05), (.58, 2.08), (.70, 2.085), (.79, 2.10), (.865, 2.135), (.92, 2.12), (1.02, 2.0)], .32, 2.4, .95)
    cabin = cabin_body([
        (-.82, .79, .76, .010, .82, .72), (-.62, .885, .735, .015, .82, .79), (-.35, 1.045, .675, .030, .805, .835), (-.10, 1.172, .615, .045, .792, .848), (.15, 1.226, .585, .055, .782, .855),
        (.40, 1.232, .572, .062, .778, .865), (.75, 1.200, .555, .060, .764, .875), (1.10, 1.130, .530, .055, .73, .885), (1.45, 1.028, .490, .042, .66, .875), (1.75, .928, .44, .025, .57, .83), (1.98, .82, .37, .01, .46, .74)],
        front=(.25, .7, .30), rear=(.95, .8, .26), rail=.12, fair=.035)
    press = outline([(-1.05, .44), (-.90, .56), (.10, .63), (.62, .62), (.74, .50), (.62, .425), (.15, .345), (-.42, .260), (-.75, .200), (-.95, .22)], r=.05)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    back = lambda p: np.clip((p[:, 2] - 1.75) / .15, 0, 1)
    lid = lambda p: (p[:, 1] > .58) * 1.0
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .014), nose_k=.07, tail_k=.035, cabin_k=.045, marks=[
        hollow(press, SIDE, .036, lambda p: 1 - smooth_step((p[:, 2] - .10) / .70), .085), arch(FZ, FR, .40, .012, .08, flank), arch(RZ, RR, .42, .014, .08, flank),
        # The strake behind the front wheel runs out along the door as a soft fold.
        crest([(-.75, .672), (-.46, .698), (.05, .716), (.50, .716)], SIDE, .012, .08, .07, flank, fade=.45),
        # The bonnet dome between the vents and a fold over the front wing.
        crest([(.24, -2.10), (.27, -1.75), (.36, -1.25), (.48, -.80)], TOP, .010, .12, .06, lid),
        crest([(.70, -1.85), (.775, -1.55), (.80, -1.25), (.79, -.85)], TOP, .010, .10, .08, lid),
        # A fold from the corner of the mouth to the front wheel, hollow below it.
        crest([(.36, .425), (.52, .425), (.72, .445), (1.0, .480)], FRONT, .015, .075, .06, lambda p: np.clip((-1.62 - p[:, 2]) / .15, 0, 1)),
        # Knife edge of the short tail.
        crest([(-1.2, .885), (.35, .882), (.62, .855), (.84, .800)], FRONT, .018, .035, .03, back)])


LAMP, LAMP_WAY = (.700, .545, -1.90), (.42, .42, -.80)
LAMP_LINE = [(.215, -.082), (.171, -.040), (.075, .006), (-.030, .032), (-.130, .044), (-.230, .042), (-.195, -.020), (-.140, -.062), (-.048, -.098), (.069, -.112), (.160, -.105)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.5), (1.14, 1.35, 2.40), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .85) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.025), .34)
    front = lambda v, n: (v[:, 2] < -1.70) & (n[:, 2] < .1)
    # One wide mouth down to the splitter, bright all round its upper edge, and a pod of small lamps beside it.
    s.inlet("mouth", outline([(-.4, .440), (.20, .436), (.285, .412), (.42, .345), (.56, .288), (.640, .215), (.690, .122), (-.4, .122)], r=.02), FRONT, front, .085, "MESH", "TRIM_GLOSS", lip=.016, lip_material="STRIPE")
    s.inlet("pod", outline([(.690, .270), (.850, .262), (.900, .210), (.925, .122), (.755, .122), (.735, .190)], r=.015), FRONT, front, .030, "TRIM_GLOSS", "TRIM_GLOSS")
    top = lambda v, n: (n[:, 1] > .25) & (v[:, 1] > .50)
    # Dark band over the middle with a bright line beside it.
    s.patch("band", outline([(-.4, -2.12), (.062, -2.12), (.085, -.5), (.085, 3), (-.4, 3)]), TOP, lambda v, n: top(v, n) & (v[:, 2] < 1.9), "BODYPAINT_SECOND")
    s.patch("band_line", outline([(.072, -2.12), (.084, -2.12), (.110, -.5), (.110, 3), (.096, 3), (.096, -.5)]), TOP, lambda v, n: top(v, n) & (v[:, 2] < 1.9), "STRIPE")
    up = from_above(.4, .25)
    # Two long vents let the air of the coolers out over the bonnet.
    vent = outline([(.285, -1.76), (.335, -1.79), (.45, -1.69), (.62, -1.39), (.715, -1.10), (.732, -.87), (.70, -.82), (.56, -.92), (.43, -1.22), (.335, -1.50)], r=.03)
    s.inlet("vent", vent, TOP, up, .060, "MESH", "CARBON_FIBER", lip=.014, lip_material="STRIPE")
    s.inlet("scoop", outline([(.16, -.90), (.235, -.98), (.30, -.90)], r=.008), TOP, up, .022, "BLACK", "BODYPAINT")
    s.inlet("pad", lambda a, b: np.hypot((a - .490) * .8 + (b + 1.900) * .5, ((b + 1.900) * .8 - (a - .490) * .5) / .55) - .042, TOP, up, .012, "BLACK", "TRIM_GLOSS")
    s.lines([(outline([(-.4, -2.02), (.36, -1.99), (.55, -1.86), (.70, -1.62), (.765, -1.30), (.760, -.86), (.74, -.70), (-.4, -.76)], r=.06), TOP, up)])
    for k in range(4):
        z = -1.44 + .062 * k
        s.inlet("gill%d" % k, outline([(.790, z), (.885, z + .012), (.885, z + .040), (.790, z + .028)], r=.005), TOP, lambda v, n: (v[:, 1] > .65) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.58, .30), (-.585, .50), (-.56, .74), (-.45, .88), (-.2, 1.4), (.44, 1.4), (.55, 1.0), (.62, .86), (.62, .66), (.57, .52), (.44, .43), (-.05, .355)], r=.06)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.12))
    flank = right_side(.6, .05)
    s.patch("sill", outline([(-1.05, .02), (-1.0, .115), (-.60, .225), (0, .318), (.42, .390), (.70, .410), (.90, .370), (1.0, .28), (1.05, .02)], r=.03), SIDE, flank, "BODYPAINT_SECOND")
    s.patch("sill_line", outline([(-1.0, .127), (-.60, .238), (0, .331), (.42, .403), (.70, .423), (.90, .383), (.90, .371), (.70, .411), (.42, .391), (0, .319), (-.60, .226), (-1.0, .115)], r=.001), SIDE, flank, "STRIPE")
    s.inlet("strake", outline([(-.945, .640), (-.870, .672), (-.60, .694), (-.44, .706), (-.44, .697), (-.60, .676), (-.735, .652), (-.725, .600), (-.735, .455), (-.775, .440), (-.93, .560)], r=.008), SIDE, right_side(.6, -.4), .060, "BLACK", "BLACK", lip=.007, lip_material="STRIPE")
    s.inlet("duct", outline([(.60, .400), (.70, .402), (.755, .385), (.70, .30), (.64, .275)], r=.012), SIDE, right_side(.6, -.4), .06, "BLACK", "BODYPAINT")
    s.inlet("pipes", outline([(-.12, .150), (-.09, .215), (.10, .222), (.07, .148)], r=.02), SIDE, right_side(.6, -.4), .05, "BLACK", "BODYPAINT")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.70, .66), (-1.80, .52), (-1.86, .36), (-1.90, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.77, .80), (1.86, .54), (1.92, .05)], open_end=True), SIDE, side), (outline([(.62, .66), (.70, .80), (.72, .93)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.60) & (n[:, 2] > -.35)
    # One thin blade of light under the edge of the tail, turning down at the corners.
    blade = outline([(-.4, .805), (.35, .801), (.62, .776), (.82, .732), (.915, .680), (.945, .605), (.925, .600), (.885, .660), (.80, .700), (.60, .741), (.35, .765), (-.4, .771)], r=.006)
    s.patch("lamp_band", blade, FRONT, behind, "TRIM_GLOSS")
    s.take("tail_light", "lamp_band", blade, FRONT, None, "TAILLIGHT", grow=-.010)
    s.inlet("tail", outline([(-.4, .500), (.46, .500), (.60, .47), (.58, .405), (-.4, .39)], r=.03), FRONT, behind, .05, "MESH", "TRIM_GLOSS", lip=.008, lip_material="TRIM_GLOSS")
    s.inlet("exit", outline([(.735, .560), (.835, .585), (.870, .40), (.780, .375)], r=.02), FRONT, behind, .06, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .335), (.55, .335), (.95, .365), (1.1, .05), (-.4, .05)], r=.02), FRONT, behind, "CARBON_FIBER")
    s.lines([(outline([(-.4, 1.68), (.46, 1.63), (.54, 1.68), (.56, 1.90), (-.4, 1.97)], r=.03), TOP, from_above(.6, .25))])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.36), (.45, -2.33), (.78, -2.20), (.965, -1.98), (.992, -1.74)], .088, .014, -1.60))
    half.append(side_plate([(-2.02, .088), (-1.77, .088), (-1.75, .20), (-1.86, .215), (-1.99, .16)], .992, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-1.96, .400, .012), (-1.89, .410, .045), (-1.80, .440, .055), (-1.735, .495, .025)]), canard(field, [(-1.98, .285, .012), (-1.90, .292, .050), (-1.80, .325, .060), (-1.74, .375, .03)])]
    whole += slats((-.40, .175, -2.12), (.40, .330, -2.15), 4, .020, "TRIM_GLOSS", 8, bow=.05)
    # Upright struts of the mouth.
    q = on_surface(field, [(x, y, -2.8) for x, y in ((.560, .275), (.590, .205), (.625, .130))], (0, 0, 1), 0, 1.2) + [0, 0, .010]
    half.append(sweep([(-.016, -.012), (.016, -.012), (.014, .010), (-.014, .010)], q, "STRIPE", up=(0, 0, -1), sharp=50))
    half.append(floor_plate([(1.030, -.88), (1.040, .74), (1.010, .95), (.70, .95), (.70, -.88)], .100, .012, "CARBON_FIBER", .004))
    half.append(block((.010, .016, 1.60), "STRIPE", .003, 1, (1.040, .100, -.07)))
    half.append(side_plate([(.50, .105), (.93, .105), (.93, .27), (.82, .28), (.64, .17)], 1.022, .007, "CARBON_FIBER", .002))
    for z in (-.055, .030):
        half += pipe((.945, .186, z), .032, .10, turn=rotation(y=70))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .018), (.75, .038), (0, .042))))
    from ..cabin import turned
    from ..fittings import axes_of
    u, v, w = axes_of(LAMP_WAY)
    # Two round projectors in each lamp.
    for a, b, r in LAMP_EYES:
        at = on_surface(field, [np.array(LAMP) + a * u + b * v + .4 * w], -w, 0, 1.2)[0] - .012 * w
        turn = np.column_stack([u, v, w])
        half.append(placed(turned(lathe([(-.030, r * .55), (-.004, r * .86), (.004, r * .92), (.004, r), (-.030, r)], "CHROME", 28, axis=2)), at, turn))
        half.append(placed(turned(lathe([(-.016, r * .74), (-.006, r * .60), (0, r * .30), (.002, 0)], "LIGHT_WHITE", 24, axis=2)), at, turn))
    half.append(light_strip(field, LAMP, LAMP_WAY, LAMP_DAY, size=.006, deep=.010))
    half += lamp_blocks(field, (.815, .195, -1.95), (.35, 0, -1), [(-.050 + .034 * k, .030 - .034 * j) for j in range(3) for k in range(4)], (.026, .026), deep=.012, r=.006)
    half += mirror_unit((1.030, .930, -.330), (.205, .115, .080), (.80, .800, -.40), shell="STRIPE", arm="CARBON_FIBER", toe=10)
    whole += wiper(field, (.0, -.74), (.06, -.14))
    half += pins(field, [(.22, -1.94), (.62, -1.72), (.71, -.94), (.46, 1.80)])
    whole.append(tow_hook((-.36, .345, -2.215)))
    from ..solid import tube
    for x, h in ((-.22, .22), (.05, .13)):
        whole.append(tube([(x, 1.215, .52), (x, 1.215 + h, .57)], [.004, .0015], "TRIM", 6, smooth=False))
    whole.append(block((.28, .034, .20), "CARBON_FIBER", .014, 3, (0, 1.238, .32), rotation(x=1)))
    whole.append(block((.24, .020, .01), "BLACK", .004, 1, (0, 1.238, .218)))
    a, b = tail_floor(1.58, 2.16, .115, .325, .84, (.12, .28, .44, .62, .82))
    half, whole = half + a, whole + b
    whole.append(block((.05, .10, .02), "TAILLIGHT", .006, 2, (0, .300, 2.09)))
    whole += two_part_wing(.955, 1.105, 1.98, .260, .080, 6, 24)
    half.append(side_plate([(1.940, 1.195), (1.945, 1.015), (2.10, .980), (2.325, .980), (2.345, 1.210), (1.96, 1.210)], .960, .010, "STRIPE", .003))
    # Swan necks hold the wing from above.
    neck = smooth_path([(1.76, .84, 0), (1.86, .905, 0), (1.915, .99, 0), (1.915, 1.08, 0), (1.945, 1.160, 0), (2.005, 1.182, 0), (2.060, 1.160, 0), (2.08, 1.120, 0)], 5)[:, :2]
    from ..field import spline
    wide = spline([(0, .070), (.3, .036), (.6, .024), (1, .018)])(np.linspace(0, 1, len(neck)))
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half.append(side_plate(np.vstack([neck + off, (neck - off)[::-1]]), .42, .012, "CARBON_FIBER", .003))
    return half, whole


LAMP_EYES = [(-.095, -.016, .036), (.055, -.056, .036)]
LAMP_DAY = [(-.205, .030), (-.130, .032), (-.032, .020), (.070, -.006), (.160, -.048)]


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .195), (RR, RW, .248, RZ, RT, .182), "fork10", dishes=(.050, .060), hub="LOCK")


EYE = (-.335, 1.015, .480)
WHEEL_AT, WHEEL_TILT = (-.335, .820, -.025), 20


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.75, 1.42), "floor": .16, "floor_x": .74, "belt": .915, "tunnel": (.19, .44), "hip": (-.335, .275, .440), "back": .97, "recline": 27,
        "dash": [(-.76, .845), (-.41, .893), (-.28, .885), (-.245, .855), (-.255, .78), (-.30, .725), (-.37, .67), (-.76, .65)], "dash_width": .77, "pod": (.897, -.245, .160, .085),
        "panel": (.02, .690, -.215, .270, .190, -8, 34), "hoop": .84, "roof_cross": False, "roof": 1.128, "rail": .522, "pillar": [(.745, .865, -.53), (.700, .955, -.38), (.650, 1.042, -.22), (.600, 1.115, -.07), (.565, 1.148, .08)],
        "pedals": (.30, -.63), "mirror": ((0, 1.085, .040), (.24, .058), (6, -14)), "switches": ["SWITCH_GREEN", "SWITCH_RED", "LABEL_WHITE", "SWITCH_YELLOW", "SWITCH_BLUE", "SWITCH"]})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (235, 120, 40)), "drilled": False, "badge": textures.badge("ASHCOMBE", "A", (8, 40, 30), (214, 216, 208), shape="round"), "script": textures.script("ASHCOMBE V8 GT3", (214, 216, 210))}
LOOK = {"BODYPAINT": ((.004, .115, .070), .35, .20), "BODYPAINT_SECOND": ((.012, .016, .020), .2, .24), "RIM": ((.028, .028, .03), .7, .32), "LOCK": ((.80, .20, .02), .6, .3), "CAGE": ((.40, .40, .41), .3, .4), "STRIPE": ((.82, .165, .010), 0, .28), "CALIPER": ((.80, .17, .01), .1, .3), "BELT": ((.012, .10, .06), 0, .75), "STITCH": ((.85, .22, .02), 0, .8)}

# A short, broad car with its engine behind the front axle and the gearbox at the back: it turns in sooner than the long-nosed Albrecht, and the turbos push hard from the middle of the revs.
PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.25, rear_wheel_inertia=1.48, mass=1345, front_share=.480, cg_height=.415,
    body_inertia=[1830, 1960, 495], collision_size=[1.96, .58, 4.45], spring=[162000, 162000, 126000, 126000], damper=[9100, 9100, 7900, 7900], arb=[54000, 28000], static_camber=[-3.4, -2.3], camber_gain=[-18, -14], roll_center=[.035, .068], torsional_stiffness=35000, unsprung_mass=[32, 36],
    gears=[2.72, 2.03, 1.62, 1.34, 1.13, .97], final_drive=3.55, efficiency=.92, upshift_time=.05, downshift_time=.055, engine_inertia=.135, idle_rpm=1150, redline_rpm=7000, rpm_points=[1000, 2000, 2800, 3600, 4500, 5400, 6200, 6800, 7000, 7400], torque_points=[300, 470, 640, 690, 690, 665, 600, 525, 490, 360],
    clutch_capacity=1050, engine_pumping_nm=52, drive="RWD", diff_power=.40, diff_coast=.34, diff_preload=90,
    brake_total=14500, brake_front=.605, asphalt_mu=1.545, curb_mu=1.17, load_sensitivity=.110, reference_load=3420, front_lat_grip=1.015, rear_lat_grip=1.045, rear_long_grip=1.13, axle_peak_slip=[.108, .108], axle_slide=[.93, .935], peak_slip_ratio=.110, front_relaxation=.215, rear_relaxation=.23,
    steering_lock_deg=32, aero_body_area=1.10, aero_front_area=1.42, aero_rear_area=1.90, aero_side_area=1.62)

EMBLEMS = [("BADGE_DECAL", (0, .665, -2.45), (0, .5, -.86), .090, 0), ("SCRIPT_DECAL", (0, .690, 2.40), (0, .1, 1), .34, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.118, -.13, .86), lid=(.72, -1.92, .001), lid2=(.88, -1.22, .001), nose=(.52, -2.4, .001), nose_way=(0, .5, -.86), mouth=(.215, -2.42, .30), bumper=(.42, -2.1, -2.2, .001), arch=(.90, .79, -1.62, .20), behind=(.95, .740, -.72, .18), behind2=(.95, .50, -.60, .001),
    number=(.560, -.33, .25), door=(.560, .19, .44), top=(.790, -.10, .34), low=(.400, -.16, .40), skirt=(.160, .30, .40), window=(1.030, .70, .16, -12), roof=(1.23, .62, .36), rail=(.590, 1.150, .22, .44), flank=(.60, .84, .16), flank2=(.80, .90, .001), haunch=(.93, .93, 1.352, .42), corner=(.58, 1.83, .001),
    glass=(1.10, 1.04, .56), deck=(.95, 1.80, .60), deck_shape="8:1", tail=(.600, 2.24, .50), plate=(.445, 2.2, .40), plate_shape="8:1", tail_side=(.70, .665, 2.1, .16), wing=(1.125, 2.11, .60), flap=(1.19, 2.25, .60), endplate=(.96, 1.095, 2.15, .34), mirror=(1.030, .930, -.40, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lid-side", "bonnet beside the band, both sides", "4:1", [((.225, 1.0, -1.48), (0, 1, -.1), .19, 0)], "both"),
    ("chin", "nose above the mouth, both sides", "4:1", [((.40, .60, -2.45), (.1, .45, -.9), .22, 0)], "both"),
    ("cheek", "front bumper under the headlamp, both sides", "4:1", [((.74, .40, -2.45), (.35, .1, -1), .22, 0)], "both"),
    ("bumper-side", "front bumper before the wheel, both sides", "1:1", [((1.1, .620, -1.10), (1, .1, -.2), .001, 0)], "both"),
    ("shoulder", "top of the rear wing, both sides", "4:1", [((.655, 1.2, 1.62), (.1, 1, 0), .20, 90)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
