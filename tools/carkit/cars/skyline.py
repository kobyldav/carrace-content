"""Kaido Horizon R: four-wheel drive coupe with a twin-turbo straight six, four round rear lamps and a tall boot wing. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Kaido Horizon R", "kaido-horizon-r", "sixturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.0
FZ, RZ = -1.3325, 1.3325
FR = RR = .327
FT, RT = .742, .747
FW, RW = .245, .245
WHEELS = ((FZ, FR, .352, .98), (RZ, RR, .352, .98))

SCREEN = outline([(-.4, .905), (.45, .903), (.68, .896), (.722, .905), (.690, .965), (.612, 1.085), (.545, 1.195), (.498, 1.262), (.465, 1.284), (.2, 1.300), (-.4, 1.305)], r=.018)
WINDOW = outline([(-.625, .892), (-.37, 1.080), (-.215, 1.190), (-.10, 1.236), (.05, 1.260), (.25, 1.268), (.47, 1.248), (.72, 1.140), (1.01, .998), (.98, .962), (.57, .938), (0, .915)], r=.016)
PILLARS = [outline([(.430, .85), (.560, .85), (.470, 1.35), (.320, 1.35)])]
SCREEN_BACK, SCREEN_LOW = .25, .89
REAR = outline([(-.4, .99), (.42, 1.01), (.505, 1.08), (.500, 1.36), (.45, 1.455), (-.4, 1.49)], r=.05)


def shape():
    z = [-2.50, -2.25, -2.05, -1.80, -1.3325, -.95, -.45, .10, .55, .95, 1.3325, 1.75, 2.05, 2.55]
    lower = lines_body(
        z, (0, .13),
        ([.60, .66, .70, .72, .73, .74, .75, .75, .75, .74, .72, .70, .68, .64], [.13, .13, .13, .13, .13, .14, .14, .14, .14, .14, .15, .16, .18, .20]),
        ([.74, .80, .835, .858, .872, .862, .856, .856, .860, .870, .886, .876, .86, .82], [.17, .17, .17, .17, .18, .18, .18, .18, .18, .18, .19, .21, .23, .25]),
        ([.75, .81, .845, .866, .882, .866, .858, .858, .863, .876, .895, .884, .866, .83], [.33, .33, .33, .35, .39, .36, .36, .36, .36, .37, .41, .42, .42, .42]),
        ([.74, .80, .838, .862, .882, .864, .854, .854, .860, .876, .896, .886, .866, .83], [.49, .50, .51, .56, .67, .62, .60, .60, .61, .63, .70, .68, .66, .65]),
        ([.70, .75, .785, .812, .838, .838, .832, .830, .832, .844, .858, .852, .836, .80], [.56, .60, .645, .700, .775, .810, .835, .855, .870, .890, .915, .925, .922, .91]),
        ([.60, .65, .685, .712, .742, .754, .760, .765, .770, .775, .780, .775, .765, .73], [.595, .640, .692, .755, .835, .868, .888, .905, .925, .945, .965, .975, .976, .965]),
        ([.42, .45, .47, .48, .50, .52, .54, .55, .56, .56, .56, .55, .54, .52], [.612, .655, .705, .770, .855, .888, .905, .915, .930, .950, .975, .986, .986, .975]),
        ([.20, .22, .23, .235, .24, .25, .26, .27, .28, .28, .28, .27, .27, .26], [.615, .652, .695, .752, .838, .880, .905, .918, .932, .953, .98, .992, .992, .98]),
        (0, [.615, .652, .693, .748, .834, .878, .905, .918, .932, .955, .982, .994, .994, .982]))
    front = nose_face([(.10, -2.225), (.16, -2.250), (.28, -2.236), (.43, -2.218), (.50, -2.200), (.535, -2.175), (.62, -2.160), (.655, -2.125), (.72, -2.04), (.85, -1.92)], .30, 3.2, .90)
    rear = tail_face([(.10, 2.09), (.22, 2.22), (.38, 2.265), (.55, 2.265), (.635, 2.255), (.670, 2.210), (.80, 2.200), (.93, 2.190), (.985, 2.205), (1.1, 2.20)], .16, 3.2, .88)
    cabin = cabin_body([
        (-1.00, .745, .725, .008, .778, .800), (-.72, .905, .700, .014, .775, .865), (-.45, 1.085, .635, .028, .772, .882), (-.14, 1.300, .560, .042, .768, .898), (.14, 1.354, .540, .050, .762, .912),
        (.50, 1.357, .535, .055, .756, .925), (.84, 1.318, .530, .052, .746, .942), (1.12, 1.205, .525, .045, .732, .955), (1.45, 1.045, .505, .028, .69, .965), (1.75, .910, .46, .02, .58, .92)],
        front=(.20, .7, .20), rear=(.85, .7, .10), rail=.36, crown=2.8, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .55) * 1.0
    scoop = outline([(-.3, -1.900), (.262, -1.900), (.300, -1.80), (.40, -1.05), (.42, -.70), (-.3, -.70)], r=.03)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .016), nose_k=.018, tail_k=.022, cabin_k=.018, marks=[
        arch(FZ, FR, .372, .014, .05, flank), arch(RZ, RR, .372, .016, .05, flank),
        # The waist fold in the haunch, the rub fold of the door, two long bonnet folds and the raised scoop.
        crest([(.40, .775), (1.00, .855), (1.40, .890), (2.60, .905)], SIDE, .012, .12, .030, lambda p: flank(p) * smooth_step((p[:, 2] - .55) / .5)),
        crest([(.400, -2.12), (.430, -1.85), (.500, -1.35), (.545, -.95)], TOP, .013, .10, .030, top),
        hollow(scoop, TOP, -.030, lambda p: (p[:, 1] > .6) * smooth_step((-.95 - p[:, 2]) / .70), .035, -.3)])


LAMP, LAMP_WAY = (.585, .610, -2.075), (.35, .28, -.89)
LAMP_LINE = [(.230, -.054), (.200, .046), (.027, .082), (-.143, .108), (-.205, .095), (-.236, .045), (-.230, -.009), (-.196, -.038), (.010, -.054)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.42), (1.02, 1.5, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .95) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.014), .40)
    front = lambda v, n: (v[:, 2] < -1.60) & (n[:, 2] < .1)
    s.inlet("grille", outline([(-.4, .606), (.310, .602), (.318, .592), (.300, .535), (-.4, .532)], r=.006), FRONT, front, .050, "BLACK", "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .432), (.305, .434), (.315, .424), (.300, .285), (.285, .276), (-.4, .276)], r=.008), FRONT, front, .090, "MESH", "BODYPAINT")
    s.inlet("slot", outline([(.516, .472), (.576, .471), (.578, .421), (.520, .422)], r=.006), FRONT, front, .035, "BLACK", "BODYPAINT")
    s.inlet("duct", outline([(.448, .343), (.720, .353), (.714, .303), (.452, .295)], r=.008), FRONT, front, .055, "BLACK", "BODYPAINT")
    s.inlet("low", outline([(.490, .230), (.726, .235), (.726, .208), (.492, .204)], r=.006), FRONT, front, .035, "BLACK", "BODYPAINT")
    s.inlet("blade", outline([(-1.945, .280), (-1.908, .355), (-1.843, .415), (-1.750, .458), (-1.712, .458), (-1.742, .278)], r=.008), SIDE, right_side(.5, .1), .045, "BLACK", "BODYPAINT")
    s.lines([(outline([(-.4, .625), (.34, .618), (.40, .555), (.42, .515), (.90, .535)], open_end=True, r=.006), FRONT, lambda v, n: front(v, n) & (v[:, 2] < -1.85) & (v[:, 1] < .66)), (outline([(-1.95, .520), (-1.60, .570)], open_end=True), SIDE, right_side(.5, .1))])
    s.lines([(outline([(.30, .252), (1.0, .262)], open_end=True), FRONT, lambda v, n: front(v, n) & (v[:, 0] > .33))])
    up = from_above(.5, .25)
    s.lines([(outline([(-.4, -2.135), (.40, -2.115), (.60, -2.02), (.700, -1.93), (.715, -1.40), (.712, -.82), (.60, -.83), (-.4, -.90)], open_end=True, r=.02), TOP, up)])
    s.inlet("scuttle", outline([(-.4, -.905), (.55, -.865), (.56, -.835), (-.4, -.868)], r=.006), TOP, up, .025, "BLACK", "TRIM_GLOSS")
    door = outline([(-.80, .285), (-.80, .45), (-.79, .72), (-.74, .87), (-.50, 1.6), (.50, 1.6), (.535, .93), (.540, .70), (.480, .42), (.30, .30)], r=.05)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.19))
    side = right_side(.5, .1)
    s.lines([(outline([(1.66, .662), (2.5, .662)], open_end=True), SIDE, lambda v, n: side(v, n) & (v[:, 2] < 1.855)), (outline([(-.99, .262), (.99, .262)], open_end=True), SIDE, right_side(.5, .2))])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.30) - .070, np.abs(b - .835) - .060), SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.85) & (n[:, 2] > -.1)
    # Four round lamps let into the tail.
    for k, (x, r) in enumerate(((.690, .078), (.500, .062))):
        ring = lambda a, b, x=x, r=r: np.hypot(a - x, b - .800) - r
        s.inlet("lamp%d" % k, ring, FRONT, behind, .022, "BLACK", "TRIM_GLOSS", lip=.006, lip_material="TRIM_GLOSS")
    s.patch("under", outline([(-.4, .300), (.50, .300), (.60, .250), (.98, .235), (.98, .05), (-.4, .05)], r=.02), FRONT, behind, "TRIM")
    s.inlet("plate_well", outline([(-.4, .560), (.270, .560), (.285, .420), (-.4, .420)], r=.012), FRONT, behind, .018, "BODYPAINT", "BODYPAINT")
    boot = outline([(-.4, 1.50), (.52, 1.47), (.64, 1.60), (.690, 1.90), (.690, 2.5), (-.4, 2.5)], r=.05)
    s.lines([(boot, TOP, from_above(.85, .3)), (outline([(-.4, .662), (1.0, .662)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    from ..cabin import turned
    from ..fittings import axes_of
    from ..solid import tube
    half, whole = [], []
    whole.append(splitter([(0, -2.300), (.40, -2.285), (.66, -2.205), (.82, -2.06), (.872, -1.88), (.880, -1.72)], .132, .014, -1.62, "TRIM"))
    whole += slats((-.29, .570, -2.140), (.29, .570, -2.140), 1, .012, "TRIM_GLOSS", 0)
    # Lamps: a round unit inside, a clear one beside it, an indicator at the outer end.
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.95, .018), (.84, .052), (0, .060))))
    a_, b_, w_ = axes_of(LAMP_WAY)
    for x, y, r in ((.085, .0, .042), (-.035, .012, .040)):
        q = on_surface(field, [np.array(LAMP) + a_ * x + b_ * y - np.array([0, 0, .5])], (0, 0, 1), 0, 1.2)[0]
        half += lamp_unit(q + [0, 0, .034], (.16, 0, -1), r * .80)
        half.append(placed(turned(lathe([(-.012, r), (.000, r * .99), (.002, r * .93), (-.004, r * .86)], "SATIN_TRIM", 28, axis=2)), q + [0, 0, .024], rotation(y=180 - 9)))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.135, .020)], (.050, .044), deep=.022, lens="LIGHT_AMBER", r=.012)
    c = on_surface(field, [(.650, .442, -2.6)], (0, 0, 1), 0, 1.2)[0]
    half.append(placed(block((.108, .060, .016), "LIGHT_AMBER", .008, 2), c + [0, 0, -.002], rotation(y=-27)))
    half += mirror_unit((.920, .965, -.500), (.190, .125, .095), (.775, .895, -.55), shell="BODYPAINT", arm="BODYPAINT", toe=8)
    half += handle(field, .36, .800, length=.16)
    whole += wiper(field, (-.42, -.80), (.16, -.62)) + wiper(field, (.14, -.82), (.62, -.50))
    # Door sill with its lower blade.
    q = on_surface(field, [(1.2, .205, z) for z in np.linspace(-.94, .94, 24)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.030, -.010), (-.016, .016), (.016, .012), (.040, -.006)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    q = on_surface(field, [(1.2, y, z) for z, y in zip(np.linspace(-.965, .955, 30), np.linspace(.488, .502, 30))], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.016, -.004), (.016, -.004), (.010, .007), (-.010, .007)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    # Four round lamps, plate and one large pipe.
    for x, r in ((.690, .070), (.500, .054)):
        z = on_surface(field, [(x, .800, 2.7)], (0, 0, -1), 0, 1.0)[0][2]
        yaw = rotation(y=10 if x > .6 else 4)
        half.append(placed(turned(lathe([(-.02, r), (-.002, r), (.004, r * .95), (.004, r * .86), (-.002, r * .84)], "TRIM_GLOSS", 32, axis=2)), (x, .800, z - .004), yaw))
        half.append(placed(turned(lathe([(-.006, r * .86), (.004, r * .74), (.010, r * .45), (.012, 0)], "TAILLIGHT", 32, axis=2)), (x, .800, z - .006), yaw))
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .490, 2.253)))
    half.append(block((.150, .032, .010), "TAILLIGHT", .004, 1, (.600, .360, 2.232), rotation(y=9)))
    whole += pipe((.470, .262, 2.275), .060, .22)
    a, b = whole.append(block((1.10, .150, .03), 'TRIM', .004, 1, (0, .230, 2.02))) or tail_floor(1.70, 2.21, .150, .250, .36, (.12, .26))
    half, whole = half + a, whole + b
    # Boot wing: a tilted blade with a dark flap on two inclined legs, rounded end plates.
    whole.append(wing([(x, 1.172, 1.965, .235, 7) for x in np.linspace(-.76, .76, 11)], "BODYPAINT", .10, .05))
    whole.append(wing([(x, 1.215, 2.025, .165, 9) for x in np.linspace(-.745, .745, 11)], "TRIM_GLOSS", .07, .02))
    half.append(side_plate([(1.935, 1.167), (1.97, 1.143), (2.13, 1.145), (2.235, 1.188), (2.245, 1.250), (2.195, 1.255), (2.01, 1.210)], .768, .018, "BODYPAINT", .006))
    half.append(side_plate([(1.850, .975), (2.050, .975), (2.065, 1.05), (2.115, 1.182), (1.980, 1.182), (1.925, 1.06)], .500, .032, "BODYPAINT", .010))
    whole.append(tube([(0, 1.345, .78), (0, 1.39, .88)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .238, FZ, FT, .172), (RR, RW, .238, RZ, RT, .165), "six", lock=False, bolts_n=5, dishes=(.028, .034), caliper_material="CALIPER")


EYE = (-.36, 1.135, .300)
WHEEL_AT, WHEEL_TILT = (-.36, .905, -.165), 24


def cockpit(field):
    z, y = -.055, -.020
    dash = [(-.84, .905), (-.50, .955), (-.37, .955), (-.335, .930), (-.340, .87), (-.355, .80), (-.40, .775), (-.42, .70), (-.48, .66), (-.84, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.86, 1.22), "floor": .20, "floor_x": .73, "belt": .905, "tunnel": (.115, .44), "back": 1.10, "face": -.34 + z,
        "pillar": [(.735, .890, -.68), (.685, .975, -.54), (.620, 1.090, -.37), (.560, 1.200, -.21), (.520, 1.262, -.09)], "pedals": (.34, -.68),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .75,
        "cluster": (.930 + y, -.345 + z, .370, .118), "dials": [(-.108, 0, .046, "GAUGE_SPEED", "speed", 320, 240), (.004, .002, .054, "GAUGE_FACE", "rpm", 11000, 240)], "lcd": (.118, 0, .070, .052), "ring": "SATIN_TRIM", "cowl_power": 3.2,
        "screen": (.0, .985 + y, -.352 + z, .150, .092, -8, 8), "vents": [(-.055, .888 + y, -.328 + z, .100, .050), (.055, .888 + y, -.328 + z, .100, .050), (-.64, .880 + y, -.324 + z, .090, .056), (.64, .880 + y, -.324 + z, .090, .056)], "vent_ring": "TRIM",
        "keys": (0, .800 + y, -.350 + z, 5, .030, 18), "knobs": [(-.050, .735 + y, -.408 + z, .016, 25), (0, .735 + y, -.408 + z, .016, 25), (.050, .735 + y, -.408 + z, .016, 25)],
        "strip": [(.840 + y, .030, "SATIN_TRIM")], "strip_x": (.12, .58), "strip_z": -.346 + z,
        "console": [(-.48, .640), (-.34, .590), (-.12, .560), (.15, .545), (.38, .545)], "shifter": (-.165, "ball"), "controls": [(-.285, -.04, "button"), (-.285, 0, "red"), (-.285, .04, "button")], "cups": .02, "armrest": (.27, .20), "brake_lever": .08,
        "hip": (-.36, .425, .295), "racing_seats": False, "seat_back": "LEATHER", "cloth": "ALCANTARA", "cloth_edge": "LEATHER", "bench": (.420, .82), "door": (-.56, .38), "pillar_z": .48, "visor": (1.268, .030, 10), "mirror": ((0, 1.200, -.085), (.23, .060), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .182, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "245/40 R18  245/40 R18"), "gauge": textures.dial(11000, 1000, 250, 8000, "x1000 r/min", digits=1000, name="HORIZON", face=(14, 14, 15)), "gauge_speed": textures.dial(320, 20, 10, None, "km/h", face=(14, 14, 15)), "badge": textures.badge("KAIDO", "HR", (150, 14, 20), (214, 216, 220)), "script": textures.script("HORIZON R", (205, 207, 212), (256, 64))}
LOOK = {"BODYPAINT": ((.010, .075, .42), .35, .16), "RIM": ((.30, .30, .31), .85, .28), "STRIPE": ((.55, .02, .03), 0, .6), "CALIPER": ((.62, .42, .05), .3, .4), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.45, .03, .04), 0, .8), "SATIN_TRIM": ((.34, .34, .36), .9, .34)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.15, rear_wheel_inertia=1.15, mass=1640, front_share=.555, cg_height=.490,
    body_inertia=[2340, 2480, 560], collision_size=[1.74, .65, 4.40], spring=[58000, 58000, 52000, 52000], damper=[5000, 5000, 4700, 4700], arb=[29000, 25000], static_camber=[-1.5, -1.4], camber_gain=[-15, -14], roll_center=[.05, .10], torsional_stiffness=20000, unsprung_mass=[40, 41],
    gears=[3.827, 2.360, 1.685, 1.312, 1.000, .793], final_drive=3.545, efficiency=.87, upshift_time=.20, downshift_time=.21, engine_inertia=.17, idle_rpm=950, redline_rpm=8000, rpm_points=[900, 2000, 3000, 3800, 4500, 5500, 6500, 7300, 8000, 8400], torque_points=[190, 265, 330, 400, 432, 430, 410, 375, 320, 240],
    turbos=[{"max_boost": .30, "wastegate": .30, "reference_rpm": 4200, "gamma": 3.0, "lag_up": .9930, "lag_down": .982}], clutch_capacity=880, engine_pumping_nm=42, drive="AWD", awd_front_share=.30, front_diff_lock=.10, rear_diff_lock=.50, diff_power=.42, diff_coast=.22, diff_preload=55,
    brake_total=14200, brake_front=.62, asphalt_mu=1.22, curb_mu=1.02, load_sensitivity=.10, reference_load=4100, front_lat_grip=1.00, rear_lat_grip=1.04, rear_long_grip=1.05, axle_peak_slip=[.132, .132], axle_slide=[.935, .950], peak_slip_ratio=.122, front_relaxation=.27, rear_relaxation=.28,
    steering_lock_deg=36, aero_body_area=.73, aero_front_area=.20, aero_rear_area=.38, aero_side_area=1.85)

EMBLEMS = [("BADGE_DECAL", (0, .568, -2.4), (0, .05, -1), .058, 0), ("SCRIPT_DECAL", (.28, .930, 2.3), (0, 0, 1), .15, 0), ("BADGE_DECAL", (0, .800, 2.4), (0, 0, 1), .070, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.262, -.10, .84), lid=(.82, -1.45, .44), lid2=(.88, -1.08, .44), nose=(.480, -2.26, .46), nose_way=(0, .1, -1), mouth=(.340, -2.26, .24), bumper=(.60, .502, -2.05, .15), arch=(.86, .83, -1.33, .22), behind=(.87, .640, -.88, .13), behind2=(.87, .40, -.89, .15),
    number=(.690, -.60, .20), door=(.690, -.12, .46), top=(.850, -.20, .48), low=(.390, -.20, .56), skirt=(.205, 0, .001), window=(1.080, .66, .14, -20), roof=(1.365, .35, .44), rail=(.575, 1.322, .28, .48), flank=(.72, .74, .16), flank2=(.86, .82, .001), haunch=(.84, .935, 1.72, .30), corner=(.52, 1.92, .26),
    glass=(1.225, 1.06, .62), deck=(.99, 1.74, .60), tail=(.730, 2.34, .34), plate=(.490, 2.36, .40), tail_side=(.62, .540, 2.3, .22), wing=(1.25, 2.05, .80), endplate=(.80, 1.200, 2.09, .15), mirror=(.920, .965, -.59, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("door-rear", "door, second row, both sides", "4:1", [((1, .585, -.12), (1, 0, 0), .34, 0)], "both"),
    ("wing-low", "underside of the boot wing", "8:1", [((0, 1.15, 2.07), (0, -.6, .8), .50, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.61, .88, -1.20), (.1, 1, -.15), .18, 0)], "both"),
    ("tail-low", "rear bumper beside the plate, both sides", "4:1", [((.62, .455, 2.3), (.1, 0, 1), .20, 0)], "both"),
]
