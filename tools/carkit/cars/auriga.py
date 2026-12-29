"""Auriga V10 GT3: mid-engined GT3 racer with a six-sided mouth, dark side blades and a high-revving V10. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Auriga V10 GT3", "auriga-v10-gt3", "v10race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12.4
FZ, RZ = -1.350, 1.350
FR, RR = .340, .355
FT, RT = .842, .838
FW, RW = .300, .310
WHEELS = ((FZ, FR, .362, 1.02), (RZ, RR, .382, 1.03))

SCREEN = outline([(-.4, .690), (.30, .692), (.62, .700), (.745, .716), (.720, .780), (.640, .905), (.570, 1.010), (.530, 1.045), (.36, 1.080), (-.4, 1.098)], r=.018)
WINDOW = outline([(-.90, .735), (-.70, .900), (-.50, 1.000), (-.30, 1.050), (-.05, 1.048), (.25, 1.018), (.55, .955), (.765, .868), (.750, .812), (.30, .795), (-.10, .775), (-.60, .748)], r=.012)
PILLARS = [outline([(.10, .7), (.135, .7), (.05, 1.3), (.015, 1.3)])]
SCREEN_BACK, SCREEN_LOW = -.2, .66
REAR = None


def shape():
    z = [-2.40, -2.20, -2.00, -1.70, -1.35, -1.00, -.55, 0, .50, .90, 1.35, 1.75, 2.05, 2.35]
    lower = lines_body(
        z, (0, .08),
        ([.74, .78, .80, .80, .80, .80, .84, .86, .86, .84, .80, .78, .74, .68], [.08, .08, .08, .08, .08, .08, .08, .08, .08, .08, .10, .15, .21, .27]),
        ([.90, .93, .95, .965, .970, .935, .925, .93, .945, .965, .985, .975, .95, .90], [.12, .12, .12, .12, .12, .13, .13, .13, .14, .16, .20, .25, .30, .36]),
        ([.90, .935, .960, .980, .985, .935, .895, .885, .905, .950, .988, .980, .95, .89], [.24, .26, .28, .32, .36, .37, .36, .36, .37, .40, .44, .47, .49, .50]),
        ([.875, .925, .955, .975, .980, .930, .895, .892, .912, .950, .985, .975, .945, .88], [.32, .37, .43, .54, .66, .63, .60, .61, .62, .64, .68, .69, .68, .66]),
        ([.77, .82, .840, .855, .865, .855, .845, .845, .855, .870, .870, .845, .80, .74], [.375, .435, .500, .640, .748, .732, .712, .728, .750, .782, .805, .785, .75, .71]),
        ([.56, .61, .64, .67, .69, .70, .71, .72, .73, .74, .74, .72, .68, .62], [.390, .455, .535, .660, .735, .722, .715, .735, .775, .820, .840, .820, .79, .75]),
        ([.38, .41, .43, .45, .47, .49, .50, .52, .54, .55, .55, .53, .50, .46], [.392, .458, .540, .645, .705, .705, .715, .745, .785, .825, .845, .828, .80, .76]),
        ([.20, .21, .22, .23, .24, .25, .26, .27, .28, .29, .29, .28, .27, .25], [.390, .456, .536, .634, .695, .70, .715, .75, .785, .825, .845, .828, .80, .76]),
        (0, [.388, .454, .533, .630, .692, .70, .715, .75, .785, .825, .845, .828, .80, .76]))
    front = nose_face([(.04, -2.21), (.10, -2.235), (.24, -2.245), (.34, -2.235), (.42, -2.195), (.48, -2.15), (.60, -2.09), (.85, -2.02)], .47, 2.3, .97)
    rear = tail_face([(.10, 1.80), (.25, 1.90), (.42, 1.97), (.58, 2.00), (.70, 2.02), (.80, 2.045), (.88, 2.04), (1.0, 1.95)], .16, 2.6, .97)
    cabin = cabin_body([
        (-1.62, .55, .78, .006, .82, .54), (-1.38, .700, .770, .008, .83, .66), (-1.05, .865, .725, .020, .83, .70), (-.70, 1.025, .650, .036, .82, .722), (-.36, 1.122, .590, .055, .81, .742),
        (-.05, 1.157, .555, .070, .80, .757), (.35, 1.135, .530, .075, .79, .782), (.80, 1.060, .500, .068, .76, .805), (1.25, .955, .460, .048, .69, .79), (1.65, .855, .40, .025, .58, .75), (2.0, .77, .32, .012, .45, .64)],
        front=(-.2, .7, .30), rear=(.60, .8, .20), rail=.30, fair=.035)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    press = outline([(-1.02, .20), (-.98, .48), (-.40, .52), (.30, .50), (.46, .38), (.46, .20)], r=.06)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.008, .008), nose_k=.045, tail_k=.02, cabin_k=.025, marks=[
        hollow(press, SIDE, .022, None, .25), arch(FZ, FR, .40, .012, .06, flank), arch(RZ, RR, .41, .012, .06, flank),
        # Fold from the front arch through the door handle, edges on the bonnet.
        crest([(-1.00, .600), (-.40, .640), (.30, .680), (.95, .745)], SIDE, .012, .16, .06, flank),
        crest([(.300, -2.20), (.355, -1.90), (.42, -1.60), (.50, -1.25)], TOP, .010, .06, .09, lambda p: (p[:, 1] > .40) * 1.0),
        crest([(-1.0, .660), (.70, .660), (.86, .640)], FRONT, .018, .035, .035, lambda p: np.clip((p[:, 2] - 1.75) / .15, 0, 1)),
        hollow(outline([(-1.0, .640), (.74, .640), (.84, .610), (.80, .500), (.70, .360), (-1.0, .340)], r=.02), FRONT, .045, lambda p: np.clip((p[:, 2] - 1.78) / .1, 0, 1), .04, -1)])


LAMP, LAMP_WAY = (.690, .470, -1.960), (.35, .45, -.82)
LAMP_LINE = [(.282, -.045), (.191, .002), (-.206, .066), (-.196, -.060), (.174, -.128)]
MASK = [(.300, -.055), (.190, .020), (-.140, .092), (-.325, .118), (-.285, -.030), (-.205, -.100), (.172, -.140)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.16, 1.3, 2.5), cell)
    s.houses(WHEELS, .62)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK, steep=-.28, band=.018)
    s.side_window(WINDOW, PILLARS)
    s.lamp(LAMP, LAMP_WAY, outline(MASK, r=.006), .42, ring=.001, name="mask", glass="TRIM_GLOSS")
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.006), .40, source="mask_glass", ring=.005)
    front = lambda v, n: (v[:, 2] < -1.70) & (n[:, 2] < .1)
    up = from_above(.4, .25)
    side = right_side(.55, .1)
    # Six-sided mouth: a dark frame with a net, three slots above it.
    s.patch("frame", outline([(-.4, .412), (.275, .408), (.480, .318), (.390, .075), (-.4, .075)], r=.012), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .345), (.280, .342), (.438, .296), (.362, .100), (-.4, .100)], r=.012), FRONT, front, .055, "MESH", "TRIM_GLOSS", source="frame")
    for k, (a, b) in enumerate(((-.1, .085), (.110, .305))):
        s.inlet("slot%d" % k, outline([(a, .452 - .02 * k), (b, .446 - .055 * k), (b, .428 - .055 * k), (a, .433 - .02 * k)], r=.004), FRONT, front, .035, "BLACK", "CARBON_FIBER")
    # Corner intakes that run round to the dive planes.
    s.inlet("corner", outline([(.470, .105), (.585, .262), (.640, .282), (.835, .290), (.850, .105)], r=.012), FRONT, front, .060, "BLACK", "BODYPAINT")
    s.lines([(outline([(-.4, -2.10), (.31, -2.06), (.385, -1.85), (.50, -1.50), (.62, -1.16), (.60, -1.12), (-.4, -1.18)], r=.02), TOP, up)])
    # Outlet across the lid: a straight blade ahead of a ramp.
    s.inlet("lid_vent", outline([(-.4, -1.722), (.318, -1.722), (.300, -1.660), (.200, -1.44), (-.4, -1.44)], r=.008), TOP, up, .055, "BODYPAINT_SECOND", "BLACK")
    s.inlet("fin_vent", outline([(.452, -1.955), (.545, -1.806), (.462, -1.806)], r=.005), TOP, up, .035, "BLACK", "CARBON_FIBER")
    s.inlet("pad", lambda a, b: np.hypot((a - .378) / .55, (b + 1.955) - .25 * (a - .38)) - .050, TOP, up, .010, "TRIM", "TRIM_GLOSS")
    for k in range(6):
        z = -1.40 + .058 * k
        s.inlet("gill%d" % k, outline([(.715, z), (.835, z + .022), (.838, z + .046), (.712, z + .026)], r=.003), TOP, lambda v, n: (v[:, 1] > .6) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.640, .135), (-.745, .325), (-.900, .715), (-.84, .84), (-.45, 1.3), (.10, 1.3), (.330, .800), (.360, .665), (.270, .215), (.20, .175)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.045))
    # The dark blade behind the door with its upright net, a small duct low before the wheel.
    s.patch("blade", outline([(.385, .670), (.800, .650), (.845, .600), (.700, .278), (.310, .200), (.258, .268), (.335, .560)], r=.020), SIDE, right_side(.6, -.6), "TRIM_GLOSS")
    s.inlet("net", outline([(.392, .655), (.440, .620), (.440, .390), (.318, .222), (.272, .270), (.345, .555)], r=.006), SIDE, None, .070, "MESH", "CARBON_FIBER", source="blade")
    s.inlet("small", outline([(.520, .150), (.780, .236), (.795, .160)], r=.006), SIDE, right_side(.6, -.6), .050, "BLACK", "CARBON_FIBER")
    s.inlet("wake", outline([(-.960, .20), (-.900, .20), (-.870, .50), (-.905, .62), (-.960, .56)], r=.008), SIDE, right_side(.6, -.5), .09, "BLACK", "CARBON_FIBER")
    s.patch("sill", outline([(-1.0, .04), (-1.0, .125), (1.05, .165), (1.05, .04)], r=.01), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    s.lines([(outline([(-1.02, .690), (-1.25, .800)], open_end=True), SIDE, side), (outline([(1.72, .72), (1.84, .50), (1.92, .05)], open_end=True), SIDE, side), (outline([(.340, .820), (.46, 1.00)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > -.1)
    s.inlet("tail", outline([(-.4, .632), (.50, .632), (.80, .638), (.845, .575), (.74, .470), (.62, .37), (-.4, .36)], r=.010), FRONT, behind, .05, "MESH", "TRIM_GLOSS", lip=.014, lip_material="TRIM_GLOSS")
    s.patch("under", outline([(-.4, .310), (.60, .310), (.92, .370), (1.0, .05), (-.4, .05)], r=.008), FRONT, behind, "CARBON_FIBER")
    # Engine cover with louvres and a small window.
    cover = outline([(-.4, .60), (.38, .58), (.45, .64), (.47, 1.55), (.42, 1.92), (-.4, 1.95)], r=.015)
    s.patch("cover", cover, TOP, from_above(.6, .3), "CARBON_FIBER")
    for k in range(5):
        z = .72 + .165 * k
        s.inlet("slat%d" % k, outline([(-.3, z), (.350 - .008 * k, z - .012), (.350 - .008 * k, z + .072), (-.3, z + .085)], r=.008), TOP, from_above(.6, .3), .045, "BLACK", "TRIM_GLOSS", source="cover")
    s.lines([(outline([(.54, .80), (.58, 1.40), (.60, 2.10)], open_end=True), TOP, from_above(.6, .5))])
    # Red band over the wing, up the pillar and on to the roof; dark field behind the lamp.
    s.patch("ink", outline([(.560, -1.80), (.80, -1.74), (.800, -1.50), (.600, -1.52)], r=.006), TOP, from_above(.45, .3), "BODYPAINT_THIRD")
    s.patch("flash", outline([(.600, -1.51), (.800, -1.49), (.860, -1.02), (.800, -.70), (.640, -.20), (.56, .22), (.30, .22), (.40, -.38), (.58, -.60), (.720, -.98), (.660, -1.22)], r=.012), TOP, lambda v, n: (v[:, 1] > .58) & (n[:, 1] > .22), "BODYPAINT_SECOND")
    s.patch("flash_roof", outline([(-.4, -.42), (.22, -.40), (.16, .02), (-.4, .22)], r=.008), TOP, from_above(1.0, .3), "BODYPAINT_SECOND")
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.290), (.42, -2.275), (.68, -2.205), (.88, -2.050), (.975, -1.900), (.992, -1.74)], .072, .016, -1.58))
    half.append(side_plate([(-1.90, .072), (-1.77, .072), (-1.75, .16), (-1.82, .16)], .990, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-1.98, .150, .03), (-1.88, .150, .075), (-1.78, .185, .08), (-1.71, .245, .035)], material="CARBON_FIBER"), canard(field, [(-1.98, .222, .03), (-1.88, .226, .070), (-1.78, .268, .075), (-1.71, .330, .035)], material="CARBON_FIBER")]
    # Uprights in the mouth and a blade in the corner intake.
    for x in (.150,):
        half.append(side_plate([(-2.200, .100), (-2.150, .100), (-2.150, .340), (-2.190, .340)], x, .010, "BODYPAINT_SECOND", .003))
    q = on_surface(field, [(x, .190, -2.8) for x in (.52, .62, .72, .82)], (0, 0, 1), 0, 1.4) + [0, 0, .030]
    half.append(sweep([(-.006, -.030), (.006, -.030), (.004, .012), (-.004, .012)], q, "CARBON_FIBER", up=(0, 0, -1), sharp=50))
    half.append(floor_plate([(.985, -.88), (.995, .70), (.975, .90), (.70, .90), (.70, -.88)], .098, .012, "CARBON_FIBER", .004))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .016), (.72, .034), (0, .040))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.140, -.060), (.080, -.052), (.020, -.044)], (.030, .040), deep=.028, r=.006, turn=8)
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.100, -.010)], (.060, .066), deep=.030, r=.010, turn=8)
    half += [light_strip(field, LAMP, LAMP_WAY, q, size=.007, deep=.009) for q in ([(.255, -.045), (.180, -.006), (-.185, .054), (-.180, -.040)], [(.250, -.052), (.172, -.112)])]
    half += mirror_unit((.985, .825, -.700), (.195, .100, .080), (.805, .735, -.76), shell="CARBON_FIBER", arm="CARBON_FIBER", toe=10, sweep_back=.35)
    whole += wiper(field, (.0, -1.18), (.04, -.52))
    whole.append(block((.655, .010, .016), "TRIM_GLOSS", .003, 1, on_surface(field, [(0, 1.0, -1.730)], (0, -1, 0), 0, .8)[0] + [0, .006, 0]))
    half += pins(field, [(.30, -2.02), (.55, -1.20), (.41, .66), (.40, 1.85)])
    whole.append(tow_hook((-.44, .180, -2.21)))
    # Hatch and aerial on the roof.
    from ..solid import tube
    lid = on_surface(field, [(0, 1.5, .10)], (0, -1, 0), 0, 1.0)[0]
    whole.append(block((.34, .012, .30), "CARBON_FIBER", .004, 1, lid + [0, .002, .06]))
    whole.append(tube([(-.26, 1.110, .30), (-.26, 1.34, .35)], [.004, .0015], "TRIM", 6, smooth=False))
    # Tail lamps: a flat ring of light on each side.
    for a, b in (((.52, .612), (.800, .618)), ((.800, .618), (.825, .580)), ((.825, .580), (.770, .530)), ((.770, .530), (.560, .526))):
        q = on_surface(field, [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 2.6) for t in np.linspace(0, 1, 4)], (0, 0, -1), 0, 1.4) - [0, 0, .008]
        half.append(sweep([(-.007, -.010), (.007, -.010), (.007, .010), (-.007, .010)], q, "TAILLIGHT", up=(0, 0, 1)))
    half += pipe((.330, .430, 2.02), .056, .16, squash=1.25)
    a, b = tail_floor(1.58, 2.10, .100, .305, .84, (.12, .28, .44, .62, .82))
    half, whole = half + a, whole + b
    whole += two_part_wing(.915, 1.090, 1.830, .240, .070, 6, 24)
    half.append(side_plate([(1.790, 1.165), (1.802, 1.000), (2.070, 1.000), (2.145, 1.04), (2.160, 1.175)], .920, .010, "CARBON_FIBER", .003))
    neck = smooth_path([(1.780, .78, 0), (1.815, .97, 0), (1.850, 1.12, 0), (1.905, 1.192, 0), (1.975, 1.188, 0), (2.040, 1.132, 0)], 5)[:, :2]
    wide = np.interp(np.linspace(0, 1, len(neck)), [0, .5, .8, 1], [.024, .018, .030, .012])
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half += [side_plate(np.vstack([neck + off, (neck - off)[::-1]]), x, .010, "CARBON_FIBER", .002) for x in (.435, .475)]
    return half, whole


def wheels():
    return wheel_set((FR, FW, .248, FZ, FT, .192), (RR, RW, .248, RZ, RT, .182), "race5twin", dishes=(.035, .070))


EYE = (-.350, .930, .130)
WHEEL_AT, WHEEL_TILT = (-.350, .738, -.345), 21


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.05, .85), "floor": .14, "floor_x": .75, "belt": .765, "tunnel": (.12, .35), "hip": (-.350, .245, .145), "back": .60, "recline": 29,
        "dash": [(-1.06, .690), (-.76, .768), (-.63, .765), (-.585, .735), (-.605, .665), (-.65, .615), (-.73, .555), (-1.06, .535)], "dash_width": .78, "pod": (.804, -.560, .165, .080),
        "panel": (.05, .620, -.525, .200, .230, -12, 22), "hoop": .50, "roof": 1.030, "rail": .480, "pillar": [(.760, .735, -.97), (.725, .800, -.86), (.660, .895, -.72), (.590, .985, -.55), (.545, 1.040, -.42)],
        "pedals": (.28, -.92), "mirror": ((0, .990, -.265), (.22, .055), (6, -14)), "switches": ["SWITCH_GREEN", "SWITCH_YELLOW", "SWITCH_RED", "LABEL_WHITE", "SWITCH", "SWITCH_BLUE"], "door": "CARBON_FIBER"})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "310/710-18  SLICK", (225, 225, 220)), "drilled": False, "grille": "hex", "badge": textures.badge("AURIGA", "A", (18, 18, 20), (208, 210, 214), shape="round"), "script": textures.script("AURIGA", (225, 226, 228))}
LOOK = {"BODYPAINT": ((.27, .275, .275), .35, .24), "BODYPAINT_SECOND": ((.62, .010, .012), 0, .20), "BODYPAINT_THIRD": ((.012, .012, .013), 0, .22), "RIM": ((.025, .025, .027), .7, .32), "LOCK": ((.60, .012, .012), .7, .3), "CAGE": ((.10, .11, .11), .2, .5), "CAGE_WHITE": ((.045, .045, .048), 0, .7), "STRIPE": ((.60, .012, .012), 0, .6), "CALIPER": ((.55, .012, .012), .1, .3), "BELT": ((.50, .012, .012), 0, .75), "STITCH": ((.60, .012, .012), 0, .8)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.3, rear_wheel_inertia=1.5, mass=1335, front_share=.425, cg_height=.420,
    body_inertia=[1690, 1820, 490], collision_size=[1.95, .55, 4.6], spring=[146000, 146000, 138000, 138000], damper=[8800, 8800, 8200, 8200], arb=[66000, 26000], static_camber=[-3.2, -2.3], camber_gain=[-17, -14], roll_center=[.035, .06], torsional_stiffness=36000, unsprung_mass=[32, 36],
    gears=[2.80, 2.10, 1.68, 1.39, 1.18, 1.03], final_drive=4.10, efficiency=.93, upshift_time=.05, downshift_time=.055, engine_inertia=.10, idle_rpm=1200, redline_rpm=8600, rpm_points=[1100, 2500, 3500, 4500, 5500, 6500, 7500, 8200, 8600, 9000], torque_points=[250, 370, 430, 485, 530, 548, 520, 478, 440, 360],
    clutch_capacity=860, engine_pumping_nm=62, drive="RWD", diff_power=.46, diff_coast=.40, diff_preload=110,
    brake_total=14300, brake_front=.60, asphalt_mu=1.55, curb_mu=1.08, load_sensitivity=.12, reference_load=3400, front_lat_grip=1.00, rear_lat_grip=1.075, rear_long_grip=1.12, axle_peak_slip=[.102, .098], axle_slide=[.89, .90], peak_slip_ratio=.104, front_relaxation=.23, rear_relaxation=.23,
    steering_lock_deg=31, aero_body_area=1.06, aero_front_area=1.30, aero_rear_area=2.05, aero_side_area=1.6)

EMBLEMS = [("BADGE_DECAL", (0, .505, -2.10), (0, .85, -.5), .070, 0), ("SCRIPT_DECAL", (0, .690, 2.24), (0, .5, .8), .30, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.030, -.46, .82), lid=(.55, -1.86, .44), lid2=(.72, -1.30, .50), nose=(.375, -2.28, .40), nose_way=(0, .1, -1), mouth=(.215, -2.36, .001), bumper=(.70, .325, -2.14, .001), arch=(.88, .74, -1.35, .14), behind=(.95, .560, -.870, .001), behind2=(.95, .640, -.66, .20),
    number=(.480, -.440, .27), door=(.320, -.18, .56), top=(.725, -.28, .56), low=(.215, -.20, .52), skirt=(.140, .02, .001), window=(.920, .42, .16, -10), roof=(1.19, -.18, .001), rail=(.520, 1.080, .02, .001), flank=(.46, .570, .22), flank2=(.750, .72, .22), haunch=(.90, .86, 1.35, .30), corner=(.56, 1.74, .16),
    deck=(.86, 1.74, .001), tail=(.665, 2.05, .001), plate=(.500, 2.00, .36), wing=(1.15, 1.93, .58), flap=(1.16, 2.075, .001), endplate=(.92, 1.080, 1.97, .28), mirror=(.985, .825, -.77, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [("cover-side", "beside the engine cover, both sides", "8:1", [((.66, .91, 1.20), (.2, 1, 0), .30, 90)], "both"),
    ("roof-side", "roof beside the red field, both sides", "4:1", [((.24, 1.2, .16), (0, 1, 0), .001, 0)], "both"),
    ("roof-back", "roof behind the hatch", "4:1", [((0, 1.2, .44), (0, 1, 0), .36, 0)]),
    ("lip", "splitter from above, both sides", "4:1", [((.80, .090, -2.24), (0, 1, 0), .001, 0)], "both"),
    ("blade", "dark blade behind the door, both sides", "4:1", [((1, .600, .660), (1, 0, 0), .001, 0)], "both"),
    ("wing-lamp", "front wing behind the lamp, both sides", "4:1", [((.92, .50, -1.66), (1, .3, -.2), .001, 0)], "both"),
    ("tail-corner", "rear bumper, outer corner, both sides", "1:1", [((.90, .47, 2.1), (.45, 0, 1), .075, 0)], "both")]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
