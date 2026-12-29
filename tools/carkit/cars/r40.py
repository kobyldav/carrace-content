"""Rosetti R40: wedge-shaped mid-engined coupe with a twin-turbo V8 and a fixed rear wing. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Rosetti R40", "rosetti-r40", "v8turbo_flat"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 17.3
FZ, RZ = -1.225, 1.225
FR, RR = .314, .333
FT, RT = .797, .803
FW, RW = .245, .335
WHEELS = ((FZ, FR, .345, 1.00), (RZ, RR, .362, 1.02))

SCREEN = outline([(-.4, .795), (.42, .785), (.672, .750), (.692, .764), (.615, .900), (.535, 1.020), (.505, 1.052), (.25, 1.080), (-.4, 1.084)], r=.016)
WINDOW = outline([(-.60, .762), (-.24, 1.040), (-.15, 1.054), (.40, 1.056), (.50, 1.036), (.86, .852), (.87, .832), (.45, .812), (-.30, .776)], r=.012)
PILLARS = [outline([(.360, .7), (.425, .7), (.470, 1.2), (.405, 1.2)]), outline([(-.455, .7), (-.432, .7), (-.232, 1.1), (-.255, 1.1)])]
SCREEN_BACK, SCREEN_LOW = .05, .69
REAR = outline([(-.4, .775), (.41, .790), (.450, .850), (.430, 1.56), (.40, 1.615), (-.4, 1.63)], r=.03)


def shape():
    z = [-2.45, -2.25, -2.00, -1.65, -1.225, -.85, -.45, 0, .45, .85, 1.225, 1.65, 2.05, 2.35]
    lower = lines_body(
        z, (0, .11),
        ([.62, .68, .72, .74, .75, .76, .77, .78, .78, .78, .76, .74, .72, .70], [.11, .11, .11, .11, .11, .11, .11, .11, .11, .11, .12, .13, .15, .17]),
        ([.82, .87, .905, .930, .940, .930, .930, .935, .950, .968, .975, .968, .950, .93], [.15, .15, .15, .15, .15, .15, .14, .14, .14, .15, .16, .18, .20, .22]),
        ([.82, .875, .915, .940, .952, .940, .935, .940, .955, .975, .985, .980, .965, .945], [.24, .26, .30, .34, .37, .37, .37, .37, .37, .38, .39, .40, .40, .40]),
        ([.79, .85, .895, .925, .940, .928, .918, .920, .935, .960, .972, .968, .952, .935], [.300, .345, .430, .550, .635, .650, .650, .655, .665, .680, .695, .705, .705, .70]),
        ([.70, .755, .790, .800, .805, .825, .838, .838, .845, .862, .870, .860, .840, .82], [.330, .385, .480, .635, .760, .790, .780, .775, .785, .805, .825, .835, .835, .83]),
        ([.50, .54, .57, .585, .59, .61, .64, .65, .65, .65, .65, .64, .62, .60], [.330, .385, .482, .622, .733, .782, .80, .82, .82, .835, .850, .858, .858, .855]),
        ([.28, .30, .31, .32, .33, .34, .34, .35, .35, .35, .35, .34, .33, .32], [.330, .385, .476, .604, .700, .770, .81, .84, .84, .845, .855, .860, .860, .855]),
        (0, [.330, .385, .474, .600, .695, .766, .81, .845, .845, .85, .857, .862, .862, .857]))
    front = nose_face([(.10, -2.215), (.15, -2.255), (.22, -2.265), (.31, -2.265), (.35, -2.262), (.40, -2.215), (.50, -2.10), (.7, -2.0)], .42, 4.0, .92)
    rear = tail_face([(.10, 1.90), (.20, 1.985), (.30, 2.025), (.45, 2.045), (.80, 2.048), (.90, 2.04), (1.1, 2.0)], .085, 3.0, .95)
    cabin = cabin_body([
        (-1.32, .56, .76, .005, .81, .60), (-1.06, .665, .745, .010, .81, .70), (-.86, .785, .715, .018, .808, .745), (-.60, .930, .655, .028, .805, .760), (-.30, 1.092, .580, .034, .800, .772),
        (0, 1.122, .548, .038, .800, .785), (.40, 1.124, .535, .040, .795, .800), (.73, 1.097, .525, .040, .785, .815), (1.06, 1.012, .512, .034, .765, .825), (1.48, .905, .490, .020, .70, .825), (1.76, .838, .45, .010, .62, .80), (2.05, .78, .40, .01, .5, .74)],
        front=(-.05, .7, .28), rear=(.60, .8, .12), rail=.45, crown=3.0, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .74) / .08, 0, 1)
    top = lambda p: (p[:, 1] > .40) * 1.0
    # Wedges pressed into the door and the sill that end in the two ducts before the rear wheel.
    high = outline([(-.36, .690), (.20, .735), (.535, .752), (.530, .575), (.20, .625)], r=.012)
    low = outline([(.30, .338), (.695, .418), (.695, .245), (.52, .275)], r=.012)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.010, .010), nose_k=.030, tail_k=.022, cabin_k=.022, marks=[
        hollow(high, SIDE, .075, lambda p: smooth_step((p[:, 2] + .36) / .90), .025, .70), hollow(low, SIDE, .060, lambda p: smooth_step((p[:, 2] - .30) / .40), .022, .70),
        arch(FZ, FR, .365, .008, .055, flank), arch(RZ, RR, .382, .010, .055, flank),
        # The bonnet lies between two straight edges, the lower body stands out below the black line.
        crest([(.475, -2.16), (.510, -1.80), (.575, -1.30), (.640, -.92)], TOP, .010, .10, .012, top),
        crest([(-2.0, .358), (-1.55, .405), (-.90, .432), (0, .438), (1.0, .438), (2.02, .445)], SIDE, .006, .10, .012, flank)])


LAMP, LAMP_WAY = (.690, .440, -1.960), (.10, .82, -.56)
LAMP_LINE = [(.151, -.201), (.101, .094), (-.144, .105), (-.114, -.015), (-.091, -.079), (-.050, -.127)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.06, 1.25, 2.15), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=from_above(.76, .2))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.008), .36)
    front = lambda v, n: (v[:, 2] < -1.60) & (n[:, 2] < .1)
    side = right_side(.5, .1)
    behind = lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > .2)
    # A long oval mouth with a square brake duct on each side.
    s.inlet("mouth", outline([(-.4, .312), (.36, .312), (.445, .300), (.440, .215), (.385, .188), (-.4, .185)], r=.028), FRONT, front, .085, "MESH", "BODYPAINT")
    s.inlet("duct", outline([(.640, .288), (.765, .286), (.760, .215), (.730, .180), (.645, .180)], r=.018), FRONT, front, .055, "MESH", "BODYPAINT")
    s.patch("lip", outline([(-.4, .128), (1.0, .128), (1.0, .04), (-.4, .04)]), FRONT, front, "TRIM")
    # The black line round the whole car.
    s.patch("belt_front", outline([(-.4, .356), (.62, .356), (.96, .357), (.96, .340), (.62, .339), (-.4, .339)], r=.001), FRONT, lambda v, n: front(v, n) & (v[:, 2] < -1.93), "TRIM_GLOSS")
    s.patch("belt", outline([(-2.2, .339), (-1.93, .340), (-1.55, .400), (-.95, .428), (0, .436), (1.0, .436), (2.10, .442), (2.10, .458), (1.0, .452), (0, .452), (-.95, .444), (-1.55, .416), (-1.93, .357), (-2.2, .356)], r=.001), SIDE, lambda v, n: side(v, n) & (v[:, 2] > -1.95) & (v[:, 2] < 1.98), "TRIM_GLOSS")
    s.patch("belt_back", outline([(-.4, .458), (1.0, .458), (1.0, .442), (-.4, .442)], r=.001), FRONT, lambda v, n: (v[:, 2] > 1.94) & (n[:, 2] > .3), "TRIM_GLOSS")
    up = from_above(.35, .25)
    s.lines([(outline([(.455, -2.16), (.485, -1.80), (.545, -1.35), (.600, -1.02)], open_end=True), TOP, up), (outline([(.515, -1.885), (.735, -1.865), (.755, -1.680), (.545, -1.600)], r=.012), TOP, up)])
    # Two small ducts in the bonnet.
    s.inlet("vent", outline([(.212, -1.310), (.322, -1.320), (.290, -1.420), (.262, -1.490)], r=.005), TOP, up, .030, "BLACK", "BODYPAINT")
    door = outline([(-.735, .180), (-.745, .45), (-.735, .72), (-.60, .80), (-.30, 1.30), (.360, 1.30), (.402, .80), (.385, .48), (.330, .29), (.225, .180)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.062))
    s.inlet("high_duct", outline([(.425, .738), (.520, .744), (.516, .600), (.452, .622)], r=.008), SIDE, right_side(.6, -.5), .050, "BLACK", "BODYPAINT")
    s.inlet("low_duct", outline([(.625, .398), (.685, .408), (.685, .255), (.625, .268)], r=.008), SIDE, right_side(.6, -.5), .050, "BLACK", "BODYPAINT")
    s.lines([(outline([(.92, .84), (1.02, .72), (1.10, .66)], open_end=True), SIDE, side), (outline([(1.62, .10), (1.62, .44)], open_end=True), SIDE, side), (outline([(-1.56, .10), (-1.56, .405)], open_end=True), SIDE, side)])
    # Five upright slots in the tail, the oil cap on the wing.
    for k in range(5):
        a = 1.785 + .046 * k
        s.inlet("slot%d" % k, outline([(a, .708), (a + .020, .708), (a + .020, .525), (a, .525)], r=.006), SIDE, side, .022, "BLACK", "BODYPAINT")
    s.lines([(lambda a, b: np.hypot(a - 1.02, b - .775) - .052, SIDE, side)])
    # Dark mesh across the tail, a tunnel under the bumper.
    s.inlet("panel", outline([(-.4, .745), (.80, .745), (.835, .715), (.835, .530), (.80, .500), (-.4, .500)], r=.02), FRONT, behind, .030, "MESH", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .262), (.60, .262), (.68, .215), (.98, .200), (.98, .04), (-.4, .04)], r=.012), FRONT, lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > -.1), "TRIM")
    boot = outline([(-.4, .735), (.450, .745), (.500, .82), (.56, 1.05), (.60, 1.52), (.60, 2.3), (-.4, 2.3)], r=.03)
    s.lines([(boot, TOP, from_above(.80, .3))])
    return s


def lamp_round(x, y, z, r, lens):
    """Round tail lamp in a dark ring, looking backwards."""
    from ..cabin import turned
    out = [placed(turned(lathe([(-.05, r + .010), (.004, r + .010), (.008, r + .004), (.004, r - .002)], "TRIM_GLOSS", 28, axis=2)), (x, y, z))]
    return out + [placed(turned(lathe([(-.01, r), (.006, r * .97), (.014, r * .72), (.018, r * .36), (.019, 0)], lens, 28, axis=2)), (x, y, z))]


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.262), (.46, -2.200), (.74, -2.045), (.885, -1.90), (.925, -1.70)], .108, .014, -1.60, "TRIM"))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.94, .016), (.80, .034), (0, .038))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.040, -.088)], (.056, .056), deep=.034, r=.022)
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.050, -.050)], (.084, .060), deep=.036, lens="LIGHT_AMBER", r=.006)
    half += mirror_unit((.925, .800, -.575), (.170, .105, .100), (.79, .745, -.60), shell="BODYPAINT", arm="BODYPAINT", toe=8)
    whole += wiper(field, (-.10, -1.00), (.42, -.86))
    # Louvres over the engine.
    for k in range(5):
        a = .93 + .125 * k
        c = on_surface(field, [(x, 1.4, a) for x in np.linspace(-.385, .385, 9)], (0, -1, 0), 0, 1.0)
        whole.append(outward(sheet(np.array([[p + [0, .002, -.030], p + [0, .020, .036], p + [0, .016, .040], p + [0, -.004, -.026], p + [0, .002, -.030]] for p in c]), "TRIM_GLOSS", sharp=30)))
    # The wing grows out of the flanks: two uprights and a straight blade with a hooked end.
    fin = [(1.43, .800), (1.545, .880), (1.665, 1.062), (1.705, 1.096), (2.032, 1.088), (2.046, 1.060), (2.046, .770), (1.80, .740)]
    half.append(side_plate(fin, .888, .052, "BODYPAINT", .012))
    whole.append(wing([(x, 1.072, 1.690, .355, 2.5) for x in np.linspace(-.89, .89, 9)], "BODYPAINT", .085, .02))
    whole.append(outward(sheet(np.array([[(x, .845, 1.985), (x, .868, 2.030), (x, .874, 2.052), (x, .862, 2.052), (x, .838, 2.030), (x, .845, 1.985)] for x in np.linspace(-.86, .86, 9)]), "BODYPAINT", sharp=40)))
    # Four round lamps, plate, reflectors and three pipes in the middle.
    for x, lens in ((.560, "TAILLIGHT"), (.728, "LIGHT_AMBER")):
        half += lamp_round(x, .625, 2.022, .066, lens)
    whole.append(block((.46, .100, .006), "LABEL_WHITE", .003, 1, (0, .370, 2.050)))
    half.append(block((.120, .048, .010), "TAILLIGHT", .004, 1, (.740, .345, 2.026), rotation(y=6)))
    for x, r in ((-.105, .046), (0, .038), (.105, .046)):
        whole += pipe((x, .205, 2.075), r, .20)
    whole.append(block((.36, .125, .05), "TRIM_GLOSS", .045, 4, (0, .205, 1.985)))
    whole.append(block((1.20, .150, .03), "TRIM", .004, 1, (0, .200, 1.90)))
    a, b = tail_floor(1.62, 1.99, .125, .200, .55, (.26, .42))
    half, whole = half + a, whole + b
    # Door catch on the wing and the badge plate behind it.
    q = on_surface(field, [(1.3, y, -.855) for y in (.445, .535)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.012, -.003), (.012, -.003), (.012, .005), (-.012, .005)], q, "TRIM_GLOSS", up=(1, 0, 0), sharp=40))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .228, FZ, FT, .165), (RR, RW, .228, RZ, RT, .165), "wedge5", dishes=(.030, .085))


EYE = (-.350, .968, .055)
WHEEL_AT, WHEEL_TILT = (-.350, .748, -.405), 25


def cockpit(field):
    z, y = -.288, -.178
    dash = [(-.98, .930), (-.52, .955), (-.37, .958), (-.330, .935), (-.330, .885), (-.350, .860), (-.352, .80), (-.40, .78), (-.42, .71), (-.48, .67), (-.98, .65)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.02, .66), "floor": .135, "floor_x": .74, "belt": .775, "tunnel": (.105, .345), "back": .60, "face": -.34 + z,
        "pillar": [(.728, .775, -.76), (.690, .850, -.62), (.640, .930, -.47), (.585, 1.008, -.32), (.548, 1.050, -.22)], "pedals": (.27, -.90),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .77,
        "cluster": (.930 + y, -.345 + z, .330, .110), "dials": [(-.102, 0, .047, "GAUGE_SPEED", "speed", 360, 240), (.010, 0, .050, "GAUGE_FACE", "rpm", 10000, 240)], "lcd": (.112, 0, .072, .060), "ring": "TRIM_GLOSS", "cowl_power": 4,
        "vents": [(-.066, .868 + y, -.334 + z, .080, .050), (.066, .868 + y, -.334 + z, .080, .050), (-.66, .880 + y, -.318 + z, .080, .050), (.66, .880 + y, -.318 + z, .080, .050)], "vent_ring": "TRIM",
        "keys": (0, .800 + y, -.350 + z, 4, .034, 18), "knobs": [(-.050, .750 + y, -.398 + z, .014, 25), (0, .750 + y, -.398 + z, .014, 25), (.050, .750 + y, -.398 + z, .014, 25)],
        "strip": [(.846 + y, .006, "STRIPE")], "strip_x": (.14, .60), "strip_z": -.336 + z,
        "console": [(-.70, .430), (-.58, .400), (-.38, .385), (-.10, .380), (.12, .380)], "shifter": (-.400, "ball"), "controls": [(-.250, -.03, "button"), (-.250, .03, "red")], "console_trim": "CARBON_FIBER",
        "hip": (-.350, .270, .050), "racing_seats": True, "seat_back": "SEAT_ACCENT", "cloth": "SEAT_ACCENT", "cloth_edge": "SEAT_ACCENT", "door": (-.72, .20), "pillar_z": .28, "visor": (1.070, -.170, 10), "mirror": ((0, 1.030, -.300), (.20, .050), (6, -14), (0, .04, -.02)),
        "wheel": "round", "wheel_radius": .180, "grip": "LEATHER", "wheel_keys": [], "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "245/40 R17  335/35 R17"), "gauge": textures.dial(10000, 1000, 250, 7750, "giri x1000", digits=1000, name="R40"), "gauge_speed": textures.dial(360, 40, 20, None, "km/h"), "badge": textures.badge("ROSETTI", "R", (225, 176, 20), (18, 18, 18)), "script": textures.script("ROSETTI", (205, 206, 210), (256, 64))}
LOOK = {"BODYPAINT": ((.56, .010, .008), .0, .16), "RIM": ((.55, .55, .56), .7, .34), "LOCK": ((.10, .10, .10), .8, .35), "STRIPE": ((.62, .012, .015), 0, .5), "CALIPER": ((.05, .05, .055), .4, .4), "BELT": ((.05, .05, .052), 0, .75), "STITCH": ((.62, .02, .02), 0, .8), "SEAT_ACCENT": ((.42, .012, .012), 0, .9)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.95, rear_wheel_inertia=1.35, mass=1340, front_share=.415, cg_height=.430,
    body_inertia=[1560, 1700, 420], collision_size=[1.92, .52, 4.20], spring=[52000, 52000, 66000, 66000], damper=[4300, 4300, 5000, 5000], arb=[26000, 19000], static_camber=[-1.4, -1.8], camber_gain=[-16, -16], roll_center=[.03, .06], torsional_stiffness=24000, unsprung_mass=[36, 44],
    gears=[2.77, 1.72, 1.23, .96, .77], final_drive=3.10, efficiency=.91, upshift_time=.22, downshift_time=.22, engine_inertia=.13, idle_rpm=1000, redline_rpm=7750, rpm_points=[1000, 2000, 2800, 3400, 4000, 5000, 6000, 7000, 7750, 8000], torque_points=[210, 270, 330, 420, 480, 478, 465, 430, 375, 300],
    turbos=[{"max_boost": .22, "wastegate": .22, "reference_rpm": 3900, "gamma": 3.4, "lag_up": .9945, "lag_down": .982}], clutch_capacity=900, engine_pumping_nm=46, drive="RWD", diff_power=.40, diff_coast=.30, diff_preload=50,
    brake_total=12600, brake_front=.60, asphalt_mu=1.24, curb_mu=1.02, load_sensitivity=.10, reference_load=3300, front_lat_grip=1.00, rear_lat_grip=1.055, rear_long_grip=1.06, axle_peak_slip=[.122, .118], axle_slide=[.93, .92], peak_slip_ratio=.118, front_relaxation=.25, rear_relaxation=.26,
    steering_lock_deg=35, aero_body_area=.66, aero_front_area=.16, aero_rear_area=.42, aero_side_area=1.6)

EMBLEMS = [("BADGE_DECAL", (0, .425, -2.2), (0, .8, -.6), .060, 0), ("SCRIPT_DECAL", (0, .800, 2.05), (0, 0, 1), .20, 0), ("BADGE_DECAL", (.93, .660, -.850), (1, .1, 0), .075, 0), ("BADGE_DECAL", (-.93, .660, -.850), (-1, .1, 0), .075, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.045, -.42, .80), lid=(.56, -1.90, .42), lid2=(.72, -1.52, .44), nose=(.375, -2.26, .001), nose_way=(0, .1, -1), mouth=(.245, -2.26, .24), bumper=(.665, .325, -2.1, .001), arch=(.90, .705, -1.22, .22), behind=(.93, .580, -.835, .001), behind2=(.93, .380, -.835, .12),
    number=(.575, -.575, .22), door=(.525, -.12, .42), top=(.705, -.52, .001), low=(.385, -.30, .56), skirt=(.155, -.05, .56), window=(.945, .565, .15, -20), roof=(1.13, .20, .42), rail=(.555, 1.080, .10, .40), flank=(.52, .72, .14), flank2=(.850, .70, .001), haunch=(.90, .835, 1.225, .36), corner=(.33, 1.80, .24),
    glass=(1.05, .86, .50), deck=(.865, 1.80, .60), tail=(.780, 2.05, .001), plate=(.370, 2.05, .38), wing=(1.10, 1.87, .70), endplate=(.92, .945, 1.86, .26), mirror=(.925, .800, -.655, .11)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("chin", "front bumper below the mouth", "8:1", [((0, .155, -2.3), (0, 0, -1), .40, 0)]),
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.93, .260, -1.74), (1, 0, -.2), .24, 0)], "both"),
    ("lid-side", "bonnet beside the ducts, both sides", "4:1", [((.46, .79, -1.10), (0, 1, -.2), .20, 0)], "both"),
    ("wing-back", "rear edge of the wing", "8:1", [((0, 1.09, 1.98), (0, 1, .1), .001, 0)]),
    ("door-rear", "sill panel before the rear wheel, both sides", "4:1", [((.95, .215, .52), (1, 0, 0), .22, 0)], "both"),
    ("tail-low", "rear bumper beside the pipes, both sides", "4:1", [((.45, .345, 2.05), (0, 0, 1), .18, 0)], "both"),
    ("fin-inner", "inner side of the wing uprights, both sides", "4:1", [((.862, .960, 1.86), (-1, 0, 0), .24, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
