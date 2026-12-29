"""Sanada Raijin IX: four-door rally saloon with a turbocharged two-litre four, a vented bonnet and a tall boot wing. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, wing, wiper

NAME, KEY, SOUND = "Sanada Raijin IX", "sanada-raijin-ix", "fourturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 13.0
FZ, RZ = -1.3125, 1.3125
FR = RR = .322
FT, RT = .757, .757
FW, RW = .235, .235
WHEELS = ((FZ, FR, .352, .97), (RZ, RR, .352, .97))

SCREEN = outline([(-.4, .900), (.45, .898), (.69, .888), (.728, .892), (.700, .955), (.630, 1.090), (.565, 1.220), (.528, 1.295), (.49, 1.318), (.22, 1.338), (-.4, 1.344)], r=.018)
WINDOW = outline([(-.600, .890), (-.42, 1.030), (-.215, 1.180), (-.05, 1.262), (.17, 1.300), (.60, 1.305), (.82, 1.270), (1.00, 1.170), (1.20, 1.010), (1.17, .965), (.70, .925), (0, .900)], r=.016)
PILLARS = [outline([(.325, .85), (.425, .85), (.345, 1.40), (.245, 1.40)]), outline([(.965, .85), (1.000, .85), (.985, 1.40), (.950, 1.40)])]
SCREEN_BACK, SCREEN_LOW = .25, .865
REAR = outline([(-.4, 1.075), (.42, 1.085), (.515, 1.14), (.505, 1.42), (.45, 1.535), (-.4, 1.57)], r=.05)


def shape():
    z = [-2.40, -2.15, -1.95, -1.70, -1.3125, -.95, -.45, .10, .55, .95, 1.3125, 1.70, 2.00, 2.45]
    lower = lines_body(
        z, (0, .13),
        ([.60, .66, .70, .72, .73, .74, .75, .75, .75, .75, .73, .71, .68, .64], [.13, .13, .13, .13, .13, .14, .14, .14, .14, .14, .15, .17, .20, .22]),
        ([.73, .79, .83, .860, .872, .862, .855, .855, .858, .866, .882, .872, .85, .81], [.17, .17, .17, .17, .18, .18, .18, .18, .18, .19, .20, .23, .25, .27]),
        ([.74, .80, .842, .872, .888, .866, .856, .855, .860, .872, .895, .884, .862, .82], [.32, .33, .33, .35, .39, .37, .36, .36, .36, .37, .41, .42, .43, .43]),
        ([.70, .760, .812, .862, .888, .866, .856, .855, .861, .876, .898, .888, .865, .825], [.47, .48, .50, .56, .67, .64, .62, .62, .63, .65, .71, .70, .68, .67]),
        ([.655, .710, .765, .822, .858, .848, .842, .840, .842, .850, .862, .855, .84, .80], [.55, .59, .640, .710, .785, .825, .850, .868, .880, .900, .925, .955, .970, .96]),
        ([.55, .605, .660, .718, .765, .775, .775, .772, .772, .774, .778, .772, .755, .72], [.585, .628, .690, .765, .835, .868, .888, .905, .920, .940, .970, 1.015, 1.028, 1.018]),
        ([.40, .43, .46, .49, .52, .54, .55, .55, .56, .56, .56, .55, .54, .52], [.590, .636, .705, .780, .850, .882, .895, .91, .930, .955, .985, 1.030, 1.042, 1.032]),
        ([.20, .22, .23, .235, .24, .25, .26, .27, .28, .28, .28, .27, .27, .26], [.590, .640, .712, .786, .855, .888, .898, .91, .932, .958, .990, 1.036, 1.048, 1.038]),
        (0, [.590, .640, .714, .788, .857, .890, .899, .91, .932, .960, .992, 1.038, 1.050, 1.040]))
    front = nose_face([(.08, -2.04), (.15, -2.105), (.24, -2.115), (.36, -2.105), (.45, -2.125), (.53, -2.125), (.585, -2.105), (.645, -2.05), (.72, -1.93), (.85, -1.78)], .40, 2.5, .89)
    rear = tail_face([(.10, 2.05), (.24, 2.19), (.40, 2.235), (.58, 2.240), (.640, 2.215), (.680, 2.165), (.85, 2.155), (1.00, 2.145), (1.055, 2.105), (1.14, 2.02)], .20, 2.8, .88)
    cabin = cabin_body([
        (-1.05, .740, .74, .010, .798, .800), (-.79, .905, .720, .014, .795, .850), (-.50, 1.095, .652, .026, .790, .870), (-.16, 1.325, .575, .042, .785, .885), (.15, 1.408, .555, .050, .780, .898),
        (.55, 1.422, .550, .054, .775, .915), (.95, 1.372, .543, .052, .765, .935), (1.25, 1.262, .530, .044, .745, .960), (1.55, 1.120, .505, .030, .70, .985), (1.85, .970, .46, .02, .60, .95)],
        front=(.18, .7, .18), rear=(.95, .7, .10), rail=.36, crown=2.8, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .55) * 1.0
    dish = outline([(-.3, -1.66), (.245, -1.66), (.300, -1.63), (.345, -1.45), (.34, -1.35), (-.3, -1.35)], r=.03)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.016, .018), nose_k=.022, tail_k=.026, cabin_k=.018, marks=[
        arch(FZ, FR, .376, .018, .05, flank), arch(RZ, RR, .376, .020, .05, flank),
        # Sharp shoulder from the front wing to the rear lamp and a soft one low on the doors.
        crest([(-1.10, .800), (-.40, .822), (.40, .842), (.95, .868), (1.9, .905)], SIDE, .010, .09, .03, lambda p: flank(p) * smooth_step((p[:, 2] + 1.0) / .3)),
        crest([(-.75, .300), (.10, .318), (.85, .350)], SIDE, .005, .05, .04, flank, fade=.3),
        # Folds of the lid that run from the grille to the pillars.
        crest([(.225, -2.06), (.330, -1.80), (.430, -1.35), (.530, -.92)], TOP, .013, .10, .025, top),
        hollow(dish, TOP, .020, lambda p: (p[:, 1] > .6) * 1.0, .030, -.3)])


LAMP, LAMP_WAY = (.610, .570, -1.90), (.36, .22, -.90)
LAMP_LINE = [(.222, -.099), (.180, -.034), (.128, .022), (-.096, .060), (-.322, .088), (-.312, -.066), (-.044, -.094)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.0, 1.5, 2.45), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > 1.04) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .40)
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    # One grille with a curved lower edge, a slot under it, then the big mouth and a pocket on each side.
    s.inlet("grille", outline([(-.4, .634), (.10, .632), (.279, .618), (.405, .598), (.375, .548), (.325, .512), (.245, .492), (-.4, .490)], r=.012), FRONT, front, .045, "MESH", "TRIM_GLOSS", lip=.006, lip_material="TRIM_GLOSS")
    s.inlet("slot", outline([(.020, .448), (.250, .426), (.248, .398), (.020, .416)], r=.006), FRONT, front, .035, "BLACK", "BODYPAINT")
    s.inlet("mouth", outline([(-.4, .368), (.292, .360), (.292, .215), (.270, .200), (-.4, .196)], r=.014), FRONT, front, .070, "MESH", "TRIM")
    s.inlet("pocket", outline([(.470, .372), (.690, .350), (.728, .310), (.735, .262), (.470, .255)], r=.014), FRONT, front, .055, "MESH", "BODYPAINT")
    s.inlet("duct", lambda a, b: np.hypot((a - .378) / 1.35, b - .262) - .040, FRONT, front, .070, "BLACK", "BODYPAINT", lip=.009, lip_material="BODYPAINT")
    s.lines([(outline([(-1.98, .475), (-1.80, .478), (-1.60, .490)], open_end=True), SIDE, right_side(.5, .1)), (outline([(.44, .165), (.60, .180), (.755, .225), (.765, .40), (.70, .44)], open_end=True, r=.03), FRONT, front)])
    up = from_above(.5, .25)
    s.lines([(outline([(-.4, -2.085), (.064, -2.075), (.316, -2.035), (.475, -1.975), (.610, -1.795), (.715, -1.450), (.722, -.93)], open_end=True, r=.03), TOP, lambda v, n: up(v, n) & (v[:, 1] > .60))])
    # Outlet of the coolers in the middle of the lid, a sharp upper edge and a small duct near the driver.
    s.inlet("vent", outline([(-.4, -1.640), (.245, -1.640), (.312, -1.610), (.292, -1.475), (-.4, -1.455)], r=.020), TOP, up, .040, "MESH", "BODYPAINT", lip=.006, lip_material="TRIM_GLOSS")
    s.inlet("nozzle", lambda a, b: np.hypot(a - .30, b + 1.13) - .012, TOP, up, .006, "BLACK", "BLACK")
    s.inlet("scuttle", outline([(-.4, -.990), (.58, -.925), (.59, -.895), (-.4, -.952)], r=.006), TOP, up, .025, "BLACK", "TRIM_GLOSS")
    wall = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .965)
    front_door = outline([(-.798, .250), (-.775, .45), (-.770, .70), (-.745, .84), (-.50, 1.6), (.300, 1.6), (.305, .90), (.300, .250)], r=.03)
    rear_door = outline([(.302, .250), (.307, .90), (.30, 1.6), (1.12, 1.6), (1.165, .92), (1.170, .76), (1.060, .64), (.935, .48), (.895, .26)], r=.03)
    s.gap(["paint", "side"], front_door, SIDE, .0045, where=wall)
    s.gap(["paint", "side"], rear_door, SIDE, .0045, where=wall)
    side = right_side(.5, .1)
    s.lines([(outline([(1.63, .660), (2.5, .655)], open_end=True), SIDE, lambda v, n: side(v, n) & (v[:, 2] < 1.80))])
    s.gap("paint", outline([(1.44, .770), (1.60, .775), (1.585, .915), (1.425, .905)], r=.02), SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.72) & (n[:, 2] > -.1)
    # Slanted rear lamps: two dark-framed round units on red glass.
    lens = outline([(.440, .735), (.470, .860), (.520, .905), (.95, .915), (.95, .715), (.70, .690), (.52, .688)], r=.016)
    s.patch("lamp_rim", lens, FRONT, lambda v, n: behind(v, n) & (v[:, 2] > 1.90), "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.008)
    s.take("tail_white", "tail_light", outline([(.480, .720), (.485, .765), (.600, .770), (.600, .705), (.52, .700)], r=.008), FRONT, None, "LENS_WHITE")
    s.take("tail_dark", "tail_light", outline([(.745, .720), (.745, .905), (.95, .905), (.95, .720)], r=.008), FRONT, None, "LIGHT_AMBER")
    s.inlet("plate_box", outline([(-.4, .800), (.290, .800), (.320, .770), (.300, .665), (-.4, .660)], r=.014), FRONT, behind, .025, "BODYPAINT", "BODYPAINT")
    s.patch("under", outline([(-.4, .385), (.250, .385), (.300, .320), (.600, .315), (.640, .290), (.660, .05), (-.4, .05)], r=.01), FRONT, behind, "TRIM")
    s.lines([(outline([(-.4, 1.63), (.50, 1.60), (.60, 1.70), (.625, 1.94), (.610, 2.5), (-.4, 2.5)], r=.05), TOP, from_above(.92, .3)), (outline([(-.4, .632), (.42, .632), (.42, .72), (.455, .860), (.51, .925), (.62, 1.05)], open_end=True, r=.02), FRONT, lambda v, n: behind(v, n) & (n[:, 2] > .3)), (outline([(.44, .660), (1.0, .655)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    from ..fittings import axes_of
    from ..solid import tube
    half, whole = [], []
    whole.append(splitter([(0, -2.135), (.42, -2.100), (.62, -2.000), (.78, -1.85), (.872, -1.70), (.885, -1.62)], .128, .024, -1.58, "BODYPAINT"))
    # Bright net of the cooler behind the mouth and a bar across the grille.
    whole.append(block((.54, .012, .020), "TRIM", .003, 1, (0, .285, -2.055)))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.95, .018), (.84, .050), (0, .060))))
    a_, b_, w_ = axes_of(LAMP_WAY)
    for x, y, r in ((.098, -.034, .038), (-.020, -.012, .054), (-.150, .012, .038)):
        q = on_surface(field, [np.array(LAMP) + a_ * x + b_ * y - np.array([0, 0, .5])], (0, 0, 1), 0, 1.2)[0]
        half += lamp_unit(q + [0, 0, .036], (.18, 0, -1), r * .86)
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.262, .032)], (.095, .055), deep=.020, lens="LIGHT_AMBER", r=.012)
    c = on_surface(field, [(1.2, .640, -.900)], (-1, 0, 0), 0, .8)[0]
    half.append(placed(block((.008, .030, .042), "LENS_WHITE", .004, 2), c))
    half += mirror_unit((.905, .960, -.480), (.195, .115, .095), (.780, .910, -.56), shell="BODYPAINT", arm="TRIM", toe=8)
    half += handle(field, .160, .805, length=.16) + handle(field, 1.020, .838, length=.16)
    whole += wiper(field, (-.42, -.87), (.16, -.70)) + wiper(field, (.14, -.88), (.62, -.60))
    # Flared sill with a small fin before the rear wheel.
    q = on_surface(field, [(1.2, .200, z) for z in np.linspace(-.93, .93, 24)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.055, -.010), (-.040, .024), (.014, .028), (.050, -.004)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .728, 2.158)))
    whole.append(block((.60, .022, .030), "BODYPAINT", .008, 2, (0, .815, 2.170)))
    whole += pipe((.440, .262, 2.250), .056, .24)
    # Diffuser with two fins under the bumper, spare plate and hook.
    whole.append(block((1.24, .240, .03), "TRIM", .004, 1, (0, .270, 2.04)))
    a, b = tail_floor(1.66, 2.20, .140, .250, .42, (.12, .26))
    half, whole = half + a, whole + b
    # Tall wing on two broad blades that rise from the boot lid.
    whole.append(wing([(x, 1.232, 1.975, .215, 6) for x in np.linspace(-.655, .655, 11)], "BODYPAINT", .11, .03))
    half.append(side_plate([(1.830, 1.030), (2.090, 1.030), (2.150, 1.120), (2.200, 1.170), (2.165, 1.280), (2.050, 1.285), (1.935, 1.215), (1.885, 1.105)], .660, .040, "BODYPAINT", .014))
    whole.append(block((1.20, .018, .045), "TAILLIGHT", .006, 2, (0, 1.058, 2.070)))
    # Row of small fins at the back edge of the roof and an aerial.
    for x in np.linspace(-.42, .42, 8):
        y = on_surface(field, [(x, 1.7, 1.02)], (0, -1, 0), 0, .8)[0][1]
        whole.append(side_plate([(.965, y - .006), (1.075, y - .012), (1.085, y + .036)], x, .006, "BODYPAINT", .001))
    whole.append(tube([(0, 1.405, .75), (0, 1.58, .87)], [.006, .0015], "TRIM", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .222, FZ, FT, .163), (RR, RW, .222, RZ, RT, .158), "twin5", lock=False, bolts_n=5, dishes=(.018, .024), caliper_material="CALIPER")


EYE = (-.365, 1.170, .250)
WHEEL_AT, WHEEL_TILT = (-.365, .935, -.215), 24


def cockpit(field):
    z, y = -.105, .012
    dash = [(-.84, .885), (-.50, .945), (-.37, .955), (-.335, .930), (-.340, .87), (-.355, .80), (-.40, .775), (-.42, .70), (-.48, .66), (-.84, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.88, 1.40), "floor": .20, "floor_x": .72, "belt": .905, "tunnel": (.115, .45), "back": 1.20, "face": -.34 + z,
        "pillar": [(.735, .895, -.70), (.695, .980, -.56), (.635, 1.100, -.38), (.580, 1.215, -.22), (.548, 1.288, -.10)], "pedals": (.35, -.70),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .74,
        "cluster": (.930 + y, -.345 + z, .380, .122), "dials": [(.0, .002, .056, "GAUGE_FACE", "rpm", 9000, 240), (-.114, 0, .046, "GAUGE_SPEED", "speed", 280, 240)], "lcd": (.114, 0, .066, .050), "ring": "SATIN_TRIM", "cowl_power": 2.4,
        "screen": (.0, .862 + y, -.345 + z, .175, .090, -6, 6), "vents": [(-.055, .945 + y, -.330 + z, .100, .042), (.055, .945 + y, -.330 + z, .100, .042), (-.64, .880 + y, -.324 + z, .076, 0), (.64, .880 + y, -.324 + z, .076, 0)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .795 + y, -.352 + z, 5, .030, 18), "knobs": [(-.060, .735 + y, -.408 + z, .022, 25), (0, .735 + y, -.408 + z, .022, 25), (.060, .735 + y, -.408 + z, .022, 25)],
        "strip": [(.850 + y, .036, "SATIN_TRIM")], "strip_x": (.14, .58), "strip_z": -.346 + z,
        "console": [(-.52, .640), (-.38, .595), (-.16, .565), (.12, .550), (.36, .550)], "shifter": (-.205, "ball"), "controls": [(-.325, -.04, "button"), (-.325, 0, "red"), (-.325, .04, "button")], "cups": .0, "armrest": (.25, .20), "brake_lever": .06,
        "hip": (-.365, .455, .250), "racing_seats": True, "seat_back": "SEAT_ACCENT", "cloth": "SEAT_ACCENT", "cloth_edge": "LEATHER", "bench": (.430, .93), "door": (-.60, .26), "pillar_z": .36, "visor": (1.318, .000, 10), "mirror": ((0, 1.245, -.110), (.23, .060), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .184, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "235/45 R17  235/45 R17"), "gauge": textures.dial(9000, 1000, 250, 7800, "x1000 r/min", digits=1000, name="RAIJIN", face=(14, 14, 15)), "gauge_speed": textures.dial(280, 20, 10, None, "km/h", face=(14, 14, 15)), "badge": textures.badge("SANADA", "S", (150, 16, 20), (232, 234, 238), shape="shield"), "script": textures.script("RAIJIN IX", (205, 207, 212), (256, 64))}
LOOK = {"BODYPAINT": ((.030, .042, .075), .55, .20), "RIM": ((.045, .046, .05), .75, .30), "STRIPE": ((.62, .03, .05), 0, .6), "CALIPER": ((.72, .02, .02), .2, .35), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.60, .03, .04), 0, .8), "SEAT_ACCENT": ((.16, .018, .022), 0, .92), "SATIN_TRIM": ((.30, .30, .32), .9, .34)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.98, rear_wheel_inertia=.96, mass=1485, front_share=.590, cg_height=.495,
    body_inertia=[2080, 2210, 500], collision_size=[1.74, .68, 4.30], spring=[48000, 48000, 47000, 47000], damper=[4400, 4400, 4200, 4200], arb=[20000, 23000], static_camber=[-1.6, -1.4], camber_gain=[-14, -15], roll_center=[.05, .10], torsional_stiffness=18000, unsprung_mass=[37, 36],
    gears=[2.909, 1.944, 1.434, 1.100, .868, .693], final_drive=4.95, efficiency=.86, upshift_time=.20, downshift_time=.21, engine_inertia=.14, idle_rpm=850, redline_rpm=7600, rpm_points=[850, 1800, 2500, 3000, 4000, 5000, 6000, 6800, 7400, 7900], torque_points=[160, 220, 320, 392, 398, 385, 352, 300, 245, 170],
    turbos=[{"max_boost": .38, "wastegate": .38, "reference_rpm": 3700, "gamma": 3.2, "lag_up": .9935, "lag_down": .980}], clutch_capacity=820, engine_pumping_nm=36, drive="AWD", awd_front_share=.50, front_diff_lock=.30, rear_diff_lock=.60, diff_power=.46, diff_coast=.26, diff_preload=60,
    brake_total=13600, brake_front=.63, asphalt_mu=1.21, curb_mu=1.02, load_sensitivity=.09, reference_load=3900, front_lat_grip=1.00, rear_lat_grip=1.005, rear_long_grip=1.03, axle_peak_slip=[.136, .140], axle_slide=[.950, .970], peak_slip_ratio=.130, front_relaxation=.27, rear_relaxation=.29,
    steering_lock_deg=38, aero_body_area=.76, aero_front_area=.14, aero_rear_area=.30, aero_side_area=1.9)

EMBLEMS = [("BADGE_DECAL", (0, .562, -2.4), (0, .05, -1), .085, 0), ("SCRIPT_DECAL", (-.30, .935, 2.4), (0, 0, 1), .17, 0), ("BADGE_DECAL", (0, .900, 2.4), (0, 0, 1), .070, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.300, -.12, .90), lid=(.80, -1.86, .34), lid2=(.95, -1.20, .52), nose=(.468, -2.3, .001), nose_way=(0, .1, -1), mouth=(.340, -2.3, .001), bumper=(.62, .425, -2.0, .19), arch=(.85, .80, -1.3125, .20), behind=(.86, .700, -.86, .001), behind2=(.88, .40, -.86, .12),
    number=(.620, -.55, .22), door=(.660, -.12, .46), top=(.850, -.20, .40), low=(.350, -.20, .54), skirt=(.265, 0, .001), window=(1.130, .72, .22, -10), roof=(1.42, .40, .46), rail=(.590, 1.360, .30, .48), flank=(.72, .62, .22), flank2=(.86, .82, .001), haunch=(.86, .93, 1.66, .24), corner=(.50, 1.95, .24),
    glass=(1.280, 1.20, .62), deck=(1.05, 1.80, .56), tail=(.545, 2.4, .50), plate=(.728, 2.35, .40), tail_side=(.62, .480, 2.4, .22), wing=(1.30, 2.075, .80), endplate=(.72, 1.180, 2.05, .13), mirror=(.905, .960, -.565, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("door-rear", "front door, second row, both sides", "4:1", [((1, .500, -.12), (1, 0, 0), .36, 0)], "both"),
    ("rear-door-low", "rear door, second row, both sides", "4:1", [((1, .480, .58), (1, 0, 0), .24, 0)], "both"),
    ("lip", "front lip below the mouth", "8:1", [((0, .172, -2.4), (0, 0, -1), .44, 0)]),
    ("lid-side", "bonnet beside the vent, both sides", "4:1", [((.56, .90, -1.36), (.1, 1, -.15), .20, 90)], "both"),
    ("wing-inner", "inner side of the wing uprights, both sides", "1:1", [((.62, 1.180, 2.05), (-1, 0, 0), .12, 0)], "both"),
    ("quarter", "rear bumper side, both sides", "1:1", [((1.2, .45, 1.90), (1, 0, .1), .13, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01]
