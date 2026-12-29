"""Meridian Centro: light mid-engined coupe with a naturally aspirated V12 and the driver in the middle. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Meridian Centro", "meridian-centro", "v12"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 14.2
FZ, RZ = -1.359, 1.359
FR, RR = .322, .358
FT, RT = .784, .736
FW, RW = .235, .315
WHEELS = ((FZ, FR, .350, 1.00), (RZ, RR, .385, 1.00))

SCREEN = outline([(-.4, .642), (.34, .652), (.58, .682), (.700, .702), (.726, .725), (.600, .880), (.478, 1.020), (.435, 1.050), (.25, 1.062), (-.4, 1.066)], r=.022)
WINDOW = outline([(-.930, .705), (-.880, .755), (-.720, .870), (-.560, .952), (-.36, .992), (-.12, .990), (.10, .955), (.36, .895), (.480, .850), (.470, .822), (.250, .785), (.02, .762), (-.42, .710), (-.86, .690)], r=.02)
PILLARS = [outline([(.232, .7), (.262, .7), (-.110, 1.1), (-.140, 1.1)])]
SCREEN_BACK, SCREEN_LOW = -.20, .55
REAR = outline([(-.4, .20), (.30, .20), (.34, .30), (.30, .62), (.26, .66), (-.4, .66)], r=.03)


def shape():
    z = [-2.30, -2.15, -1.90, -1.65, -1.36, -1.05, -.70, -.30, .10, .55, .95, 1.36, 1.70, 1.98]
    lower = lines_body(
        z, (0, .11),
        ([.60, .68, .74, .77, .78, .79, .80, .80, .80, .80, .79, .78, .74, .70], [.12, .12, .12, .12, .12, .12, .12, .12, .12, .12, .12, .13, .15, .18]),
        ([.70, .80, .855, .885, .895, .885, .88, .88, .885, .89, .895, .895, .88, .85], [.15, .15, .15, .15, .15, .16, .17, .17, .17, .17, .17, .19, .22, .25]),
        ([.72, .82, .872, .90, .908, .90, .895, .895, .90, .905, .910, .910, .90, .875], [.26, .28, .31, .34, .36, .36, .35, .35, .36, .38, .40, .42, .44, .46]),
        ([.73, .815, .865, .890, .898, .885, .865, .855, .862, .880, .896, .905, .895, .87], [.34, .39, .48, .56, .60, .59, .57, .59, .61, .64, .67, .69, .70, .70]),
        ([.64, .72, .752, .768, .772, .770, .775, .775, .770, .770, .770, .770, .75, .72], [.385, .475, .598, .710, .742, .730, .715, .735, .775, .83, .875, .896, .892, .872]),
        ([.40, .44, .46, .47, .48, .50, .54, .56, .56, .56, .56, .55, .54, .52], [.385, .455, .530, .585, .630, .665, .70, .74, .79, .845, .89, .912, .908, .886]),
        ([.20, .22, .23, .24, .24, .25, .26, .28, .28, .28, .28, .27, .27, .26], [.385, .452, .522, .578, .620, .655, .70, .74, .79, .845, .89, .912, .908, .888]),
        (0, [.385, .450, .520, .575, .615, .650, .70, .74, .79, .845, .89, .912, .908, .888]))
    front = nose_face([(.10, -2.17), (.15, -2.215), (.22, -2.27), (.30, -2.295), (.36, -2.27), (.42, -2.18), (.50, -2.06), (.7, -1.8)], .33, 2.6, .92)
    rear = tail_face([(.10, 1.80), (.20, 1.88), (.35, 1.945), (.60, 1.950), (.80, 1.968), (.90, 1.958), (1.1, 1.88)], .16, 2.6, .92)
    cabin = cabin_body([
        (-1.75, .505, .60, .005, .60, .45), (-1.50, .628, .60, .006, .66, .56), (-1.20, .772, .575, .014, .72, .63), (-.95, .885, .55, .024, .775, .69), (-.70, .995, .52, .034, .80, .725), (-.45, 1.082, .495, .046, .805, .745),
        (-.20, 1.122, .48, .054, .800, .765), (.10, 1.122, .47, .058, .785, .79), (.45, 1.080, .45, .058, .75, .82), (.85, 1.000, .42, .050, .69, .84), (1.25, .930, .38, .03, .6, .84), (1.7, .86, .34, .01, .5, .8)],
        front=(-.35, .7, .42), rear=(.3, .8, .15), rail=.30, crown=2.6, fair=.04)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .74) / .08, 0, 1)
    # The wedge that runs back over the door into the rear wing and the long duct under it.
    high = outline([(-.665, .394), (-.625, .418), (.10, .520), (.335, .530), (.090, .500), (-.25, .404)], r=.006)
    low = outline([(-.370, .238), (-.310, .262), (.240, .340), (.70, .440), (.90, .540), (.90, .610), (.60, .520), (.20, .392)], r=.008)
    vent = outline([(-.1, -1.975), (.105, -1.975), (.315, -1.495), (-.1, -1.485)], r=.006)
    # A mouth on either side; the middle of the nose floats above the road.
    pocket = outline([(.292, .322), (.60, .345), (.86, .335), (.87, .185), (.44, .168), (.330, .205)], r=.03)

    def nose(p, d):
        return smax(d, -np.maximum(np.maximum(np.abs(p[:, 0]) - .30, p[:, 1] - .195 + .3 * np.maximum(np.abs(p[:, 0]) - .18, 0)), p[:, 2] + 1.95), .05)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.006, .006), nose_k=.10, tail_k=.05, cabin_k=.035, extra=nose, marks=[
        hollow(high, SIDE, .030, lambda p: smooth_step((p[:, 2] + .72) / .5) * .5 + .5, .022, .70), hollow(low, SIDE, .034, lambda p: smooth_step((p[:, 2] + .42) / .7) * .6 + .4, .030, .70),
        # Air for the cabin comes through a wedge in the lid.
        lambda p: -.050 * smooth_step(-vent(np.abs(p[:, 0]), p[:, 2]) / .012) * smooth_step((p[:, 2] + 1.98) / .46) * (p[:, 1] > .4),
        lambda p: -.030 * smooth_step(-pocket(np.abs(p[:, 0]), p[:, 1]) / .03) * (p[:, 2] < -1.9),
        arch(FZ, FR, .372, .004, .055, flank), arch(RZ, RR, .405, .004, .055, flank)])


LAMP, LAMP_WAY = (.690, .545, -1.93), (.16, .72, -.68)
LAMP_LINE = [(.268, -.058), (.210, .200), (.040, .222), (-.075, .221), (-.145, .205), (-.086, .063), (-.001, -.022)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.40), (1.0, 1.30, 2.10), cell)
    s.houses(WHEELS, .60)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK, steep=-.30, band=.018)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=from_above(.80, .2))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.02), .325)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    side = right_side(.5, .1)
    behind = lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > .2)
    up = from_above(.35, .25)
    # Two mouths with a slot under each, the towing eye between them.
    s.inlet("mouth", outline([(.445, .312), (.60, .322), (.735, .318), (.775, .262), (.735, .205), (.60, .192), (.470, .205), (.440, .255)], r=.02), FRONT, front, .050, "MESH", "TRIM")
    s.inlet("slot", outline([(.42, .150), (.76, .156), (.76, .143), (.42, .136)], r=.005), FRONT, front, .020, "BLACK", "BODYPAINT")
    s.inlet("eye", outline([(-.1, .300), (.030, .300), (.030, .268), (-.1, .268)], r=.010), FRONT, front, .015, "BLACK", "BODYPAINT")
    s.patch("lamp_low", outline([(.412, .388), (.445, .400), (.625, .396), (.662, .384), (.655, .368), (.430, .362)], r=.012), FRONT, front, "TRIM_GLOSS")
    s.patch("flash", outline([(.422, .386), (.448, .394), (.560, .392), (.560, .371), (.435, .368)], r=.008), FRONT, None, "LIGHT_AMBER", source="lamp_low")
    s.patch("park", outline([(.565, .392), (.625, .390), (.652, .382), (.648, .373), (.565, .371)], r=.006), FRONT, None, "LIGHT_WHITE", source="lamp_low")
    s.lines([(outline([(-.4, -2.100), (.140, -2.090), (.215, -2.060), (.442, -1.630), (.505, -1.40), (.505, -1.1), (-.4, -1.1)], r=.03), TOP, up),
             (outline([(-.4, .352), (.30, .349), (.60, .368), (.93, .362)], open_end=True), FRONT, lambda v, n: front(v, n) & (n[:, 1] < .9)),
             (outline([(.62, -1.30), (.61, -1.68), (.86, -1.60)], open_end=True), TOP, up),
             (outline([(-1.80, .10), (-1.86, .36)], open_end=True), SIDE, side)])
    s.inlet("scoop", outline([(-.4, .27), (.30, .27), (.27, .345), (-.4, .345)]), TOP, lambda v, n: v[:, 1] > 5, .02, "BLACK", "BODYPAINT")
    # The door reaches into the roof and takes the sill with it.
    door = outline([(-.990, .690), (-.845, .487), (-.720, .380), (-.30, .175), (-.150, .175), (-.140, .240), (.330, .690), (.420, .800), (.30, .93), (.06, 1.30), (-.42, 1.30), (-.75, .93)], r=.02)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .30) & (n[:, 0] > .05))
    s.gap(["paint"], lambda a, b: np.abs(a) - .30, TOP, .0045, where=lambda v, n: (v[:, 1] > 1.0) & (v[:, 2] > -.43) & (v[:, 2] < .10) & (v[:, 0] > .2))
    s.lines([(outline([(.72, .905), (.80, .60), (.84, .470)], open_end=True), SIDE, side), (outline([(.975, .46), (.30, .22), (.30, .10)], open_end=True), SIDE, lambda v, n: side(v, n) & (v[:, 1] < .24))])
    s.inlet("ear", outline([(.515, .865), (.575, .905), (.690, .862), (.660, .838)], r=.012), SIDE, right_side(.4, -.2), .030, "MESH", "TRIM_GLOSS")
    # Tail: dark panel with the lamps, a slotted bumper and a tunnel below it.
    s.inlet("panel", outline([(-.4, .800), (.60, .800), (.745, .775), (.775, .715), (.755, .635), (.66, .600), (-.4, .600)], r=.03), FRONT, behind, .035, "MESH", "TRIM_GLOSS")
    s.inlet("grate", outline([(.42, .515), (.78, .515), (.79, .435), (.45, .435)], r=.02), FRONT, behind, .030, "MESH", "BODYPAINT")
    s.patch("under", outline([(-.4, .400), (.34, .400), (.42, .300), (.98, .270), (.98, .04), (-.4, .04)], r=.02), FRONT, lambda v, n: (v[:, 2] > 1.75) & (n[:, 2] > -.1), "TRIM")
    lid = outline([(-.4, .42), (.40, .42), (.52, .75), (.60, 1.05), (.63, 1.66), (-.4, 1.66)], r=.03)
    s.lines([(lid, TOP, from_above(.80, .3)), (outline([(-.4, 1.70), (.60, 1.70), (.60, 2.2), (-.4, 2.2)], r=.03), TOP, from_above(.80, .3)), (outline([(1.76, .10), (1.76, .55), (1.99, .57)], open_end=True), SIDE, side)])
    return s


def lamp_round(x, y, z, r, lens):
    """Round tail lamp in a dark ring, looking backwards."""
    from ..cabin import turned
    out = [placed(turned(lathe([(-.06, r + .010), (.004, r + .010), (.008, r + .004), (.004, r - .002)], "TRIM_GLOSS", 28, axis=2)), (x, y, z))]
    return out + [placed(turned(lathe([(-.01, r), (.006, r * .97), (.014, r * .72), (.018, r * .36), (.019, 0)], lens, 28, axis=2)), (x, y, z))]


def snorkel(field):
    """Air box on the roof: a low hood with an open front."""
    rows, floor = [], []
    for z, w, h in ((-.400, .150, .034), (-.36, .156, .038), (-.25, .162, .040), (-.05, .150, .034), (.15, .120, .022), (.34, .080, .004)):
        base = on_surface(field, [(x, 1.4, z) for x in np.linspace(-w - .045, w + .045, 15)], (0, -1, 0), 0, 1.0)
        t = np.clip((w + .040 - np.abs(np.linspace(-w - .045, w + .045, 15))) / .070, 0, 1)
        lean = -.018 * (z < -.39)
        rows.append(base + np.column_stack([0 * t, h * smooth_step(t) - .002, lean * t]))
        floor.append(base + [0, .003, 0])
    top = outward(sheet(np.array(rows), "BODYPAINT", sharp=50))
    low = [(p, q) for p, q in zip(np.array(floor[0])[3:12], np.array(rows[0])[3:12])]
    mouth = sheet(np.array([[a + [0, 0, .030], b + [0, -.004, .034]] for a, b in low]), "BLACK")
    if mouth["vertices"][:, 5].sum() > 0:
        mouth = flipped(mouth)
    if top["vertices"][:, 4].sum() < 0:
        top = flipped(top)
    return [top, mouth]


def fittings(field):
    half, whole = [], []
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.94, .016), (.80, .040), (0, .045))))
    for x, z, q in ((.690, -1.775, .050), (.560, -1.815, .038)):
        c = on_surface(field, [(x, 1.0, z)], (0, -1, 0), 0, .9)[0]
        half += lamp_unit(c + [0, -.040, .030], (.05, .25, -1), q)
    half += mirror_unit((.930, .815, -.93), (.185, .120, .115), (.800, .720, -.965), shell="BODYPAINT", arm="BODYPAINT", toe=8)
    whole += wiper(field, (-.02, -1.43), (.52, -1.20))
    whole += snorkel(field)
    # Louvres over the engine.
    for k in range(4):
        a = .70 + .085 * k
        c = on_surface(field, [(x, 1.4, a) for x in np.linspace(-.40 - .03 * k, .40 + .03 * k, 9)], (0, -1, 0), 0, 1.0)
        whole.append(outward(sheet(np.array([[p + [0, .001, -.026], p + [0, .012, .026], p + [0, .008, .028], p + [0, -.006, -.022], p + [0, .001, -.026]] for p in c]), "TRIM_GLOSS", sharp=30)))
    # Small spoiler at the end of the lid, brake air ducts beside it.
    whole.append(wing([(x, .902 - .03 * (abs(x) / .6) ** 4, 1.755, .215, 5) for x in np.linspace(-.60, .60, 13)], "BODYPAINT", .10, .02))
    for x, lens in ((.500, "TAILLIGHT"), (.665, "LIGHT_AMBER")):
        half += lamp_round(x, .702, 1.945 - .16 * (x / .92) ** 2.6, .058, lens)
    whole.append(block((.46, .100, .006), "LABEL_WHITE", .003, 1, (0, .480, 1.968)))
    whole.append(block((.84, .170, .05), "TRIM_GLOSS", .02, 2, (0, .320, 1.87)))
    for x in (-.165, -.055, .055, .165):
        whole += pipe((x, .325, 1.965), .042, .20)
    a, b = tail_floor(1.52, 1.90, .130, .250, .62, (.18, .36, .54))
    half, whole = half + a, whole + b
    # Catch behind the window and the turn signal on the wing.
    half.append(block((.020, .030, .052), "CHROME", .008, 2, on_surface(field, [(1.2, .785, .400)], (-1, 0, 0), 0, .7)[0]))
    half.append(block((.012, .026, .034), "LIGHT_AMBER", .005, 2, on_surface(field, [(1.2, .560, -.935)], (-1, 0, 0), 0, .7)[0]))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .216, FZ, FT, .166), (RR, RW, .216, RZ, RT, .152), "twin5", dishes=(.028, .070))


EYE = (0, .930, -.175)
WHEEL_AT, WHEEL_TILT = (0, .735, -.700), 23


def cockpit(field):
    z, y = -.583, -.190
    dash = [(-.93, .775), (-.80, .865), (-.66, .930), (-.52, .955), (-.37, .958), (-.330, .935), (-.330, .885), (-.350, .860), (-.352, .80), (-.40, .78), (-.42, .71), (-.48, .67), (-.93, .67)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.32, .72), "floor": .135, "floor_x": .76, "belt": .735, "tunnel": (.085, .190), "back": .66, "face": -.34 + z,
        "pillar": [(.745, .725, -1.06), (.680, .780, -.93), (.600, .880, -.80), (.530, .965, -.66), (.470, 1.030, -.52)], "pedals": (.27, -1.19),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .74,
        "seats": [(0, .255, -.245), (-.440, .255, .260), (.440, .255, .260)], "console_x": .330,
        "cluster": (.930 + y, -.345 + z, .420, .120), "dials": [(-.140, -.004, .044, "GAUGE_SPEED", "speed", 400, 240), (0, .002, .054, "GAUGE_FACE", "rpm", 9000, 240), (.140, -.004, .044, "GAUGE_SMALL", None)], "lcd": (.140, -.022, .034, .016), "ring": "TRIM_GLOSS", "cowl_power": 3.2,
        "vents": [(-.310, .885 + y, -.334 + z, .090, .046), (.310, .885 + y, -.334 + z, .090, .046), (-.56, .880 + y, -.318 + z, .080, .046), (.56, .880 + y, -.318 + z, .080, .046)], "vent_ring": "TRIM",
        "keys": (.330, .815 + y, -.350 + z, 5, .032, 18), "knobs": [(-.370, .812 + y, -.352 + z, .013, 18), (-.330, .812 + y, -.352 + z, .013, 18), (-.290, .812 + y, -.352 + z, .013, 18)],
        "strip": [(.850 + y, .005, "STRIPE")], "strip_x": (.26, .66), "strip_z": -.336 + z,
        "console": [(-1.00, .470), (-.86, .430), (-.66, .405), (-.40, .395), (-.24, .380)], "shifter": (-.660, "ball"), "controls": [(-.500, -.03, "button"), (-.500, .03, "red"), (-.42, 0, "knob")], "console_trim": "CARBON_FIBER",
        "hip": (0, .255, -.245), "racing_seats": True, "seat_width": .225, "seat_back": "SEAT_ACCENT", "cloth": "LEATHER", "cloth_edge": "SEAT_ACCENT", "door": (-.90, -.10), "pillar_z": .30, "visor": (1.066, -.420, 12), "mirror": ((0, 1.035, -.580), (.20, .048), (5, 0), (0, .04, -.02)),
        "wheel": "round", "wheel_radius": .175, "grip": "LEATHER", "wheel_keys": [], "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "235/45 R17  315/45 R17"), "gauge": textures.dial(9000, 1000, 250, 7500, "giri x1000", digits=1000, name="V12"), "gauge_speed": textures.dial(400, 50, 10, None, "km/h"), "gauge_small": textures.dial(120, 20, 10, 110, "oil C"),
            "badge": textures.badge("MERIDIAN", "M", (20, 20, 22), (206, 208, 212)), "script": textures.script("MERIDIAN", (24, 24, 26), (256, 64))}
LOOK = {"BODYPAINT": ((.36, .37, .39), .55, .22), "RIM": ((.50, .51, .53), .8, .30), "LOCK": ((.55, .38, .10), .8, .35), "STRIPE": ((.55, .02, .02), 0, .5), "CALIPER": ((.05, .05, .055), .4, .4), "BELT": ((.42, .015, .015), 0, .75), "STITCH": ((.45, .02, .02), 0, .8), "SEAT_ACCENT": ((.30, .30, .31), 0, .85)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.95, rear_wheel_inertia=1.35, mass=1235, front_share=.425, cg_height=.420,
    body_inertia=[1480, 1620, 400], collision_size=[1.82, .54, 4.20], spring=[46000, 46000, 60000, 60000], damper=[4100, 4100, 4800, 4800], arb=[24000, 15000], static_camber=[-1.2, -1.6], camber_gain=[-16, -16], roll_center=[.03, .06], torsional_stiffness=30000, unsprung_mass=[34, 42],
    gears=[3.23, 2.19, 1.71, 1.39, 1.16, .93], final_drive=2.37, efficiency=.92, upshift_time=.20, downshift_time=.20, engine_inertia=.13, idle_rpm=950, redline_rpm=7500, rpm_points=[950, 2000, 3000, 4000, 5000, 5600, 6500, 7000, 7500, 7800], torque_points=[400, 520, 575, 620, 645, 650, 640, 625, 590, 420],
    clutch_capacity=1050, engine_pumping_nm=70, drive="RWD", diff_power=.40, diff_coast=.25, diff_preload=50,
    brake_total=13200, brake_front=.60, asphalt_mu=1.27, curb_mu=1.04, load_sensitivity=.10, reference_load=3200, front_lat_grip=1.00, rear_lat_grip=1.06, rear_long_grip=1.06, axle_peak_slip=[.122, .118], axle_slide=[.93, .92], peak_slip_ratio=.118, front_relaxation=.25, rear_relaxation=.26,
    steering_lock_deg=34, aero_body_area=.51, aero_front_area=.12, aero_rear_area=.24, aero_side_area=1.6)

EMBLEMS = [("SCRIPT_DECAL", (0, .405, -2.2), (0, .8, -.6), .110, 0), ("BADGE_DECAL", (0, .855, 2.0), (0, 0, 1), .050, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.000, -.64, .76), lid=(.50, -2.00, .24), lid2=(.72, -1.36, .001), nose=(.375, -2.26, .001), nose_way=(0, .1, -1), mouth=(.225, -2.26, .001), bumper=(.56, .435, -2.1, .18), arch=(.86, .78, -1.34, .26), behind=(.93, .430, -.900, .12), behind2=(.93, .300, -.880, .14),
    number=(.605, -.640, .16), door=(.605, -.22, .40), top=(.700, -.40, .50), low=(.420, .06, .001), skirt=(.210, -.02, .50), window=(.945, .280, .15, -18), roof=(1.13, .05, .001), rail=(.420, 1.080, -.12, .30), flank=(.62, .58, .16), flank2=(.850, .70, .001), haunch=(.84, .87, 1.30, .36), corner=(.62, 1.82, .16),
    glass=(1.05, .60, .001), deck=(.92, 1.50, .70), tail=(.860, 2.05, .46), plate=(.480, 2.05, .40), wing=(.93, 1.92, .001), mirror=(.930, .850, -1.05, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("lid-side", "bonnet beside the duct, both sides", "4:1", [((.30, .79, -1.78), (0, 1, -.3), .12, -66)], "both"),
    ("roof-side", "roof beside the air box, both sides", "4:1", [((.30, 1.2, .18), (.1, 1, 0), .20, 90)], "both"),
    ("chin", "nose between the mouths", "8:1", [((0, .335, -2.3), (0, 0, -1), .34, 0)]),
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.93, .300, -1.80), (1, 0, -.2), .16, 0)], "both"),
    ("door-rear", "panel before the rear wheel, both sides", "4:1", [((.95, .290, .56), (1, 0, 0), .34, 0)], "both"),
    ("tail-low", "rear bumper, outer corner, both sides", "4:1", [((.62, .555, 2.05), (0, 0, 1), .22, 0)], "both"),
    ("deck-side", "engine lid beside the louvres, both sides", "4:1", [((.55, 1.2, 1.30), (.1, 1, .1), .22, 90)], "both"),
]
