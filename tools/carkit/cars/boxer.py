"""Rikuto Zephyr: four-door rally saloon with a turbocharged flat four, a bonnet scoop and a tall boot wing. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, wing, wiper

NAME, KEY, SOUND = "Rikuto Zephyr", "rikuto-zephyr", "boxerturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.2
FZ, RZ = -1.27, 1.27
FR = RR = .317
FT, RT = .745, .7475
FW, RW = .225, .225
WHEELS = ((FZ, FR, .343, .96), (RZ, RR, .345, .96))

SCREEN = outline([(-.4, .872), (.45, .870), (.69, .858), (.728, .868), (.700, .930), (.630, 1.070), (.565, 1.200), (.528, 1.268), (.49, 1.292), (.22, 1.312), (-.4, 1.318)], r=.018)
WINDOW = outline([(-.640, .872), (-.40, 1.045), (-.215, 1.180), (-.07, 1.240), (.17, 1.285), (.55, 1.295), (.80, 1.268), (1.00, 1.180), (1.25, 1.020), (1.21, .985), (.70, .945), (0, .900)], r=.016)
PILLARS = [outline([(.315, .85), (.415, .85), (.335, 1.38), (.235, 1.38)]), outline([(.985, .85), (1.020, .85), (1.000, 1.38), (.965, 1.38)])]
SCREEN_BACK, SCREEN_LOW = .25, .845
REAR = outline([(-.4, 1.03), (.42, 1.045), (.515, 1.12), (.505, 1.42), (.45, 1.535), (-.4, 1.57)], r=.05)


def shape():
    z = [-2.40, -2.15, -1.95, -1.70, -1.27, -.90, -.45, .10, .55, .95, 1.27, 1.70, 2.00, 2.45]
    lower = lines_body(
        z, (0, .14),
        ([.58, .64, .68, .70, .71, .73, .74, .74, .74, .73, .71, .69, .66, .62], [.14, .14, .14, .14, .14, .15, .15, .15, .15, .15, .16, .18, .20, .22]),
        ([.71, .77, .81, .835, .852, .848, .845, .845, .848, .853, .862, .85, .83, .79], [.18, .18, .18, .18, .19, .19, .19, .19, .19, .20, .21, .23, .25, .27]),
        ([.72, .785, .825, .848, .864, .852, .847, .847, .851, .858, .872, .862, .845, .805], [.32, .33, .33, .35, .39, .37, .36, .36, .36, .37, .41, .42, .43, .43]),
        ([.70, .765, .808, .840, .864, .852, .846, .846, .851, .860, .876, .866, .845, .805], [.48, .49, .505, .56, .66, .62, .61, .62, .63, .65, .70, .69, .67, .66]),
        ([.65, .715, .760, .795, .826, .830, .828, .828, .832, .840, .848, .838, .82, .78], [.54, .58, .63, .695, .768, .805, .835, .862, .885, .905, .925, .945, .952, .94]),
        ([.56, .61, .650, .690, .735, .752, .758, .762, .766, .770, .772, .762, .745, .71], [.575, .615, .665, .725, .805, .842, .868, .895, .920, .945, .970, .998, 1.005, .995]),
        ([.40, .43, .46, .48, .50, .52, .54, .55, .56, .56, .56, .55, .54, .52], [.585, .625, .675, .735, .815, .850, .872, .90, .928, .955, .982, 1.012, 1.018, 1.007]),
        ([.20, .22, .23, .235, .24, .25, .26, .27, .28, .28, .28, .27, .27, .26], [.585, .627, .678, .737, .812, .848, .870, .90, .930, .958, .987, 1.018, 1.024, 1.012]),
        (0, [.585, .627, .678, .736, .810, .846, .868, .90, .930, .960, .989, 1.020, 1.026, 1.014]))
    front = nose_face([(.10, -2.03), (.17, -2.075), (.25, -2.070), (.37, -2.100), (.46, -2.090), (.53, -2.070), (.60, -2.050), (.645, -2.01), (.72, -1.91), (.85, -1.78)], .38, 2.6, .87)
    rear = tail_face([(.10, 2.03), (.24, 2.17), (.40, 2.235), (.56, 2.240), (.615, 2.225), (.655, 2.165), (.85, 2.150), (.97, 2.130), (1.03, 2.085), (1.12, 2.00)], .20, 2.8, .86)
    cabin = cabin_body([
        (-1.05, .700, .74, .010, .778, .790), (-.79, .862, .712, .014, .775, .835), (-.50, 1.060, .645, .026, .772, .852), (-.16, 1.300, .565, .042, .768, .875), (.15, 1.375, .545, .050, .765, .900),
        (.55, 1.390, .540, .054, .760, .925), (.95, 1.345, .535, .052, .750, .950), (1.25, 1.235, .525, .044, .735, .972), (1.55, 1.090, .505, .030, .69, .988), (1.85, .950, .46, .02, .60, .95)],
        front=(.18, .7, .18), rear=(.95, .7, .10), rail=.36, crown=2.8, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .55) * 1.0
    scoop = outline([(-.3, -1.395), (.222, -1.395), (.250, -1.375), (.335, -1.10), (.33, -.80), (-.3, -.80)], r=.02)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .016), nose_k=.022, tail_k=.026, cabin_k=.018, marks=[
        arch(FZ, FR, .366, .016, .05, flank), arch(RZ, RR, .368, .018, .05, flank),
        crest([(-1.10, .790), (-.40, .800), (.40, .812), (.95, .835)], SIDE, .007, .10, .04, lambda p: flank(p) * smooth_step((p[:, 2] + 1.0) / .3)),
        crest([(.235, -2.06), (.300, -1.80), (.385, -1.35), (.470, -.90)], TOP, .010, .10, .025, top),
        hollow(scoop, TOP, -.078, lambda p: (p[:, 1] > .6) * smooth_step((-.82 - p[:, 2]) / .50), .022, -.3)])


LAMP, LAMP_WAY = (.590, .600, -1.90), (.35, .32, -.88)
LAMP_LINE = [(.216, -.105), (.180, -.041), (.128, .016), (.046, .064), (-.082, .094), (-.196, .106), (-.212, .090), (-.198, .031), (-.152, -.036), (-.101, -.076), (-.049, -.096), (.073, -.098)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.30), (1.0, 1.5, 2.40), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > 1.0) & (n[:, 1] > .2) & (v[:, 0] < .60))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.014), .40)
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    # Winged grille: a shield in the middle, a mesh field on each side.
    s.inlet("shield", outline([(-.4, .615), (.120, .612), (.150, .590), (.142, .505), (.115, .478), (-.4, .472)], r=.02), FRONT, front, .045, "MESH", "BODYPAINT", lip=.010, lip_material="CHROME")
    s.inlet("grille", outline([(.200, .598), (.420, .602), (.385, .524), (.205, .520)], r=.006), FRONT, front, .040, "MESH", "BODYPAINT")
    s.inlet("mouth", outline([(-.4, .378), (.395, .382), (.405, .370), (.425, .282), (.410, .270), (-.4, .262)], r=.008), FRONT, front, .080, "MESH", "TRIM")
    s.inlet("fog", lambda a, b: np.hypot((a - .610) / 1.5, b - .305) - .040, FRONT, front, .040, "BODYPAINT", "BODYPAINT")
    s.inlet("blade", outline([(-1.715, .425), (-1.665, .435), (-1.675, .370), (-1.705, .260), (-1.735, .240), (-1.745, .270)], r=.006), SIDE, right_side(.5, .1), .030, "BLACK", "BODYPAINT")
    s.inlet("scoop", outline([(-.4, .866), (.212, .860), (.228, .798), (-.4, .802)], r=.008), FRONT, lambda v, n: (np.abs(v[:, 2] + 1.39) < .07) & (n[:, 2] < -.25) & (v[:, 1] > .77), .150, "BLACK", "BODYPAINT")
    s.lines([(outline([(-1.95, .470), (-1.78, .500), (-1.55, .515)], open_end=True), SIDE, right_side(.5, .1)), (outline([(.455, .200), (.470, .330), (.500, .375), (.700, .385), (.715, .20)], open_end=True, r=.02), FRONT, front)])
    up = from_above(.5, .25)
    s.lines([(outline([(-.4, -2.02), (.42, -1.985), (.62, -1.80), (.705, -1.66), (.720, -1.25), (.715, -.86), (.60, -.865), (-.4, -.945)], open_end=True, r=.02), TOP, lambda v, n: up(v, n) & (v[:, 1] > .60))])
    s.inlet("scuttle", outline([(-.4, -.950), (.58, -.885), (.59, -.855), (-.4, -.912)], r=.006), TOP, up, .025, "BLACK", "TRIM_GLOSS")
    wall = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .965)
    front_door = outline([(-.780, .285), (-.785, .45), (-.775, .72), (-.73, .86), (-.50, 1.6), (.300, 1.6), (.352, .92), (.350, .285)], r=.03)
    rear_door = outline([(.352, .285), (.354, .92), (.30, 1.6), (1.10, 1.6), (1.125, 1.00), (1.100, .82), (.960, .66), (.875, .48), (.845, .30)], r=.03)
    s.gap(["paint", "side"], front_door, SIDE, .0045, where=wall)
    s.gap(["paint", "side"], rear_door, SIDE, .0045, where=wall)
    side = right_side(.5, .1)
    s.lines([(outline([(1.60, .651), (2.5, .650)], open_end=True), SIDE, lambda v, n: side(v, n) & (v[:, 2] < 1.725))])
    s.gap("paint", lambda a, b: np.hypot(a - 1.52, b - .830) - .070, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.72) & (n[:, 2] > -.1)
    # Big rear lamps with a round unit in the lower corner and a clear field above.
    lens = outline([(.410, .668), (.435, .700), (.490, .800), (.545, .848), (.650, .872), (.90, .885), (.90, .672), (.60, .662)], r=.014)
    s.patch("lamp_rim", lens, FRONT, lambda v, n: behind(v, n) & (v[:, 2] > 1.90), "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.007)
    s.take("tail_white", "tail_light", outline([(.520, .770), (.560, .828), (.660, .848), (.740, .850), (.745, .775)], r=.010), FRONT, None, "LENS_WHITE")
    s.take("tail_dark", "tail_light", outline([(.605, .752), (.770, .752), (.770, .690), (.605, .690)], r=.008), FRONT, None, "LIGHT_AMBER")
    s.patch("under", outline([(-.4, .500), (.290, .500), (.310, .425), (.640, .420), (.665, .400), (.675, .05), (-.4, .05)], r=.01), FRONT, behind, "TRIM")
    boot = outline([(-.4, 1.585), (.50, 1.55), (.60, 1.66), (.625, 1.90), (.610, 2.5), (-.4, 2.5)], r=.05)
    s.lines([(boot, TOP, from_above(.92, .3)), (outline([(-.4, .600), (.30, .604), (.385, .655), (.470, .815), (.52, .88), (.60, .905), (.62, 1.05)], open_end=True, r=.02), FRONT, lambda v, n: behind(v, n) & (n[:, 2] > .3)), (outline([(.42, .655), (1.0, .650)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    from ..cabin import turned
    from ..fittings import axes_of
    from ..solid import tube
    half, whole = [], []
    whole.append(splitter([(0, -2.115), (.42, -2.085), (.62, -1.985), (.78, -1.83), (.862, -1.68), (.870, -1.60)], .150, .026, -1.56, "BODYPAINT"))
    whole.append(block((.70, .014, .05), "TRIM", .003, 1, (0, .325, -2.00)))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.95, .018), (.84, .050), (0, .060))))
    a_, b_, w_ = axes_of(LAMP_WAY)
    for x, y, r in ((-.040, -.002, .056), (.078, -.040, .040)):
        q = on_surface(field, [np.array(LAMP) + a_ * x + b_ * y - np.array([0, 0, .5])], (0, 0, 1), 0, 1.2)[0]
        half += lamp_unit(q + [0, 0, .040], (.16, 0, -1), r * .76)
        half.append(placed(turned(lathe([(-.012, r), (.000, r * .99), (.002, r * .93), (-.004, r * .86)], "SATIN_TRIM", 28, axis=2)), q + [0, 0, .028], rotation(y=180 - 9)))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.150, .066)], (.070, .040), deep=.020, lens="LIGHT_AMBER", r=.012)
    c = on_surface(field, [(.635, .305, -2.6)], (0, 0, 1), 0, 1.2)[0]
    half += lamp_unit(c + [0, 0, .006], (.2, 0, -1), .026)
    c = on_surface(field, [(1.2, .600, -.86)], (-1, 0, 0), 0, .8)[0]
    half.append(placed(block((.008, .026, .055), "LIGHT_AMBER", .003, 2), c))
    half += mirror_unit((.900, .940, -.470), (.190, .115, .095), (.775, .895, -.55), shell="BODYPAINT", arm="TRIM", toe=8)
    half += handle(field, .215, .800, length=.16) + handle(field, .985, .850, length=.16)
    whole += wiper(field, (-.42, -.83), (.16, -.66)) + wiper(field, (.14, -.84), (.62, -.56))
    # Flared sill.
    q = on_surface(field, [(1.2, .225, z) for z in np.linspace(-.90, .90, 24)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.050, -.010), (-.034, .022), (.014, .024), (.050, -.004)], q, "BODYPAINT", up=(0, 1, 0), sharp=40))
    q = on_surface(field, [(.505, .705, 2.7), (.525, .705, 2.7)], (0, 0, -1), 0, 1.0)
    yaw = rotation(y=float(np.degrees(np.arctan2(q[0][2] - q[1][2], .02))))
    half.append(placed(turned(lathe([(-.010, .046), (.004, .046), (.008, .042), (.004, .038)], "TRIM_GLOSS", 28, axis=2)), q[0], yaw))
    half.append(placed(turned(lathe([(.000, .038), (.006, .030), (.010, .016), (.011, 0)], "TAILLIGHT", 28, axis=2)), q[0], yaw))
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .425, 2.246)))
    whole.append(block((.46, .016, .030), "BODYPAINT", .006, 2, (0, .545, 2.245)))
    whole += pipe((-.440, .262, 2.260), .056, .24)
    whole.append(block((1.30, .270, .03), "TRIM", .004, 1, (0, .290, 2.02)))
    a, b = tail_floor(1.62, 2.15, .150, .250, .34, (.12, .25))
    half, whole = half + a, whole + b
    # Tall wing: blade between two broad end plates that stand on the boot lid, a low lip below.
    whole.append(wing([(x, 1.288, 1.950, .215, 6) for x in np.linspace(-.635, .635, 11)], "BODYPAINT", .11, .03))
    half.append(side_plate([(1.800, 1.000), (2.110, 1.000), (2.180, 1.075), (2.210, 1.140), (2.170, 1.318), (2.095, 1.330), (1.940, 1.314), (1.925, 1.260), (1.985, 1.100), (1.940, 1.048), (1.810, 1.035)], .640, .040, "BODYPAINT", .012))
    whole.append(wing([(x, 1.030, 1.930, .200, 4) for x in np.linspace(-.625, .625, 11)], "BODYPAINT", .10, .02))
    whole.append(tube([(0, 1.375, .85), (0, 1.42, .95)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .222, FZ, FT, .163), (RR, RW, .222, RZ, RT, .158), "race10", lock=False, bolts_n=5, dishes=(.018, .024), caliper_material="CALIPER")


EYE = (-.355, 1.150, .260)
WHEEL_AT, WHEEL_TILT = (-.355, .915, -.200), 24


def cockpit(field):
    z, y = -.090, -.010
    dash = [(-.84, .885), (-.50, .945), (-.37, .955), (-.335, .930), (-.340, .87), (-.355, .80), (-.40, .775), (-.42, .70), (-.48, .66), (-.84, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.86, 1.36), "floor": .21, "floor_x": .72, "belt": .895, "tunnel": (.115, .45), "back": 1.20, "face": -.34 + z,
        "pillar": [(.735, .865, -.70), (.690, .950, -.56), (.625, 1.075, -.38), (.570, 1.190, -.22), (.540, 1.262, -.10)], "pedals": (.35, -.70),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .74,
        "cluster": (.930 + y, -.345 + z, .380, .122), "dials": [(.0, .002, .056, "GAUGE_FACE", "rpm", 9000, 240), (-.114, 0, .046, "GAUGE_SPEED", "speed", 280, 240)], "lcd": (.114, 0, .066, .050), "ring": "SATIN_TRIM", "cowl_power": 2.4,
        "screen": (.0, .862 + y, -.345 + z, .175, .090, -6, 6), "vents": [(-.055, .945 + y, -.330 + z, .100, .042), (.055, .945 + y, -.330 + z, .100, .042), (-.64, .880 + y, -.324 + z, .076, 0), (.64, .880 + y, -.324 + z, .076, 0)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .795 + y, -.352 + z, 5, .030, 18), "knobs": [(-.056, .735 + y, -.408 + z, .020, 25), (0, .735 + y, -.408 + z, .020, 25), (.056, .735 + y, -.408 + z, .020, 25)],
        "strip": [(.850 + y, .036, "SATIN_TRIM")], "strip_x": (.14, .58), "strip_z": -.346 + z,
        "console": [(-.52, .640), (-.38, .595), (-.16, .565), (.12, .550), (.36, .550)], "shifter": (-.205, "ball"), "controls": [(-.325, -.04, "button"), (-.325, 0, "red"), (-.325, .04, "button")], "cups": .0, "armrest": (.25, .20), "brake_lever": .06,
        "hip": (-.355, .440, .255), "racing_seats": True, "seat_back": "SEAT_ACCENT", "cloth": "SEAT_ACCENT", "cloth_edge": "LEATHER", "bench": (.430, .93), "door": (-.60, .26), "pillar_z": .36, "visor": (1.292, .000, 10), "mirror": ((0, 1.220, -.110), (.23, .060), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .184, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "225/45 R17  225/45 R17"), "gauge": textures.dial(9000, 1000, 250, 7800, "x1000 r/min", digits=1000, name="ZEPHYR", face=(14, 14, 15)), "gauge_speed": textures.dial(280, 20, 10, None, "km/h", face=(14, 14, 15)), "badge": textures.badge("RIKUTO", "Z", (16, 44, 120), (222, 224, 230), shape="round"), "script": textures.script("ZEPHYR", (205, 207, 212), (256, 64))}
LOOK = {"BODYPAINT": ((.006, .045, .36), .30, .16), "RIM": ((.50, .33, .10), .75, .32), "STRIPE": ((.62, .03, .05), 0, .6), "CALIPER": ((.62, .46, .10), .3, .4), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.03, .10, .45), 0, .8), "SEAT_ACCENT": ((.02, .07, .34), 0, .92), "SATIN_TRIM": ((.38, .38, .40), .9, .34)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.98, rear_wheel_inertia=.96, mass=1570, front_share=.585, cg_height=.500,
    body_inertia=[2160, 2290, 520], collision_size=[1.70, .68, 4.25], spring=[46000, 46000, 42000, 42000], damper=[4300, 4300, 4000, 4000], arb=[21000, 20000], static_camber=[-1.3, -1.4], camber_gain=[-14, -15], roll_center=[.05, .10], torsional_stiffness=18000, unsprung_mass=[37, 36],
    gears=[3.636, 2.235, 1.521, 1.137, .891, .707], final_drive=4.44, efficiency=.86, upshift_time=.20, downshift_time=.21, engine_inertia=.14, idle_rpm=850, redline_rpm=7800, rpm_points=[850, 2000, 2800, 3500, 4100, 5000, 6000, 6800, 7600, 8000], torque_points=[165, 230, 310, 385, 408, 392, 345, 288, 230, 170],
    turbos=[{"max_boost": .38, "wastegate": .38, "reference_rpm": 3700, "gamma": 3.2, "lag_up": .9935, "lag_down": .980}], clutch_capacity=820, engine_pumping_nm=36, drive="AWD", awd_front_share=.42, front_diff_lock=.25, rear_diff_lock=.45, diff_power=.46, diff_coast=.26, diff_preload=60,
    brake_total=13600, brake_front=.63, asphalt_mu=1.19, curb_mu=1.02, load_sensitivity=.09, reference_load=3900, front_lat_grip=1.00, rear_lat_grip=1.015, rear_long_grip=1.03, axle_peak_slip=[.136, .140], axle_slide=[.950, .970], peak_slip_ratio=.130, front_relaxation=.27, rear_relaxation=.29,
    steering_lock_deg=38, aero_body_area=.76, aero_front_area=.12, aero_rear_area=.34, aero_side_area=1.9)

EMBLEMS = [("BADGE_DECAL", (0, .560, -2.3), (0, .05, -1), .066, 0), ("SCRIPT_DECAL", (-.30, .935, 2.3), (0, 0, 1), .15, 0), ("BADGE_DECAL", (0, .820, 2.4), (0, 0, 1), .070, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.272, -.12, .88), lid=(.74, -1.66, .40), lid2=(.90, -1.12, .38), nose=(.428, -2.3, .42), nose_way=(0, .1, -1), mouth=(.340, -2.3, .001), bumper=(.60, .445, -2.0, .19), arch=(.84, .80, -1.27, .20), behind=(.86, .700, -.86, .001), behind2=(.86, .38, -.86, .13),
    number=(.660, -.55, .22), door=(.665, -.08, .46), top=(.850, -.18, .44), low=(.370, -.18, .54), skirt=(.265, 0, .001), window=(1.110, .72, .22, -10), roof=(1.39, .40, .46), rail=(.585, 1.335, .30, .48), flank=(.68, .62, .22), flank2=(.86, .82, .001), haunch=(.83, .955, 1.62, .26), corner=(.52, 1.86, .26),
    glass=(1.255, 1.17, .62), deck=(1.02, 1.72, .56), tail=(.720, 2.3, .34), plate=(.425, 2.35, .40), tail_side=(.60, .540, 2.3, .22), wing=(1.36, 2.05, .80), endplate=(.70, 1.190, 2.11, .13), mirror=(.900, .940, -.555, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("door-rear", "front door, second row, both sides", "4:1", [((1, .530, -.10), (1, 0, 0), .36, 0)], "both"),
    ("rear-door-low", "rear door, second row, both sides", "4:1", [((1, .500, .60), (1, 0, 0), .24, 0)], "both"),
    ("lip", "front lip below the mouth", "8:1", [((0, .215, -2.3), (0, 0, -1), .44, 0)]),
    ("lid-side", "bonnet beside the scoop, both sides", "4:1", [((.55, .88, -1.20), (.1, 1, -.15), .18, 0)], "both"),
    ("wing-inner", "inner side of the wing uprights, both sides", "1:1", [((.62, 1.180, 2.11), (-1, 0, 0), .12, 0)], "both"),
]
