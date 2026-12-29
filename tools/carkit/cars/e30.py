"""Kestra C3 87: small angular two-door saloon with box flares and a high-revving four-cylinder. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, lamp_unit, lathe, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Kestra C3 87", "kestra-c3-87", "four_race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 19.6
FZ, RZ = -1.2825, 1.2825
FR = RR = .304
FT, RT = .706, .712
FW, RW = .225, .225
WHEELS = ((FZ, FR, .330, .92), (RZ, RR, .334, .92))

SCREEN = outline([(-.4, .892), (.45, .888), (.655, .872), (.690, .882), (.660, .945), (.595, 1.075), (.532, 1.200), (.502, 1.260), (.470, 1.284), (-.4, 1.300)], r=.016)
WINDOW = outline([(-.650, .872), (-.44, 1.045), (-.27, 1.190), (-.205, 1.236), (-.05, 1.260), (.40, 1.276), (.89, 1.280), (.975, 1.262), (1.15, 1.125), (1.345, .930), (1.335, .892), (.40, .882)], r=.014)
PILLARS = [outline([(.375, .80), (.505, .80), (.480, 1.35), (.385, 1.35)])]
SCREEN_BACK, SCREEN_LOW = .15, .862
REAR = outline([(-.4, 1.07), (.42, 1.085), (.500, 1.13), (.495, 1.42), (.45, 1.515), (-.4, 1.545)], r=.04)


def shape():
    z = [-2.30, -2.05, -1.85, -1.65, -1.2825, -.90, -.45, .10, .55, .95, 1.2825, 1.70, 2.00, 2.40]
    lower = lines_body(
        z, (0, .13),
        ([.64, .68, .70, .71, .71, .72, .72, .72, .72, .72, .71, .70, .69, .66], [.13, .13, .13, .13, .13, .14, .14, .14, .14, .14, .14, .15, .17, .19]),
        ([.76, .785, .795, .800, .804, .802, .800, .800, .800, .802, .804, .800, .795, .775], [.17, .17, .17, .17, .17, .17, .17, .17, .17, .17, .18, .19, .21, .23]),
        ([.765, .79, .800, .806, .810, .808, .806, .806, .806, .808, .810, .806, .80, .78], [.32, .33, .34, .35, .37, .35, .34, .34, .34, .35, .37, .39, .40, .40]),
        ([.755, .785, .798, .805, .810, .808, .806, .806, .806, .808, .810, .806, .80, .78], [.49, .50, .51, .53, .57, .56, .55, .55, .55, .56, .59, .60, .60, .60]),
        ([.735, .765, .780, .790, .800, .800, .798, .798, .798, .799, .800, .796, .79, .77], [.60, .625, .650, .675, .715, .735, .750, .755, .757, .760, .765, .768, .768, .76]),
        ([.70, .730, .745, .757, .770, .774, .775, .775, .775, .775, .774, .770, .762, .745], [.62, .652, .683, .713, .765, .805, .838, .848, .852, .857, .866, .880, .882, .87]),
        ([.52, .54, .55, .56, .57, .58, .59, .59, .60, .60, .60, .60, .59, .58], [.632, .665, .698, .730, .790, .840, .872, .88, .888, .897, .913, .934, .937, .92]),
        ([.26, .27, .275, .28, .285, .29, .295, .30, .30, .30, .30, .30, .295, .29], [.640, .674, .707, .740, .802, .852, .882, .89, .898, .907, .924, .946, .950, .93]),
        (0, [.643, .677, .711, .745, .808, .858, .886, .893, .90, .910, .928, .950, .954, .933]))
    front = nose_face([(.10, -1.955), (.145, -2.010), (.20, -2.015), (.30, -1.975), (.325, -1.995), (.350, -2.030), (.455, -2.035), (.482, -2.010), (.500, -1.965), (.56, -1.960), (.665, -1.950), (.70, -1.90), (.80, -1.75)], .20, 3.0, .82)
    rear = tail_face([(.10, 2.06), (.17, 2.15), (.30, 2.20), (.345, 2.240), (.475, 2.245), (.505, 2.215), (.525, 2.150), (.62, 2.145), (.80, 2.135), (.90, 2.115), (.94, 2.06), (1.0, 2.0)], .13, 3.4, .82)
    cabin = cabin_body([
        (-1.00, .740, .720, .008, .776, .800), (-.76, .892, .698, .012, .772, .845), (-.50, 1.080, .625, .020, .768, .862), (-.20, 1.298, .545, .032, .764, .868), (.10, 1.352, .535, .038, .760, .872),
        (.50, 1.362, .535, .040, .756, .875), (.98, 1.350, .535, .040, .752, .880), (1.19, 1.300, .532, .038, .748, .884), (1.39, 1.180, .528, .030, .742, .888), (1.63, 1.005, .52, .018, .72, .895), (1.84, .82, .50, .01, .66, .86)],
        front=(.10, .6, .12), rear=(.95, .6, .05), rail=.26, crown=3.4, fair=.022)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .08, 0, 1)
    # Box flares with a sharp upper edge.
    box_front = outline([(-2.6, .770), (-1.95, .745), (-1.30, .722), (-.80, .706), (-.770, .690), (-.745, .30), (-.745, -.2), (-2.6, -.2)], r=.02)
    box_rear = outline([(.86, -.2), (.86, .30), (.845, .55), (.875, .688), (.93, .708), (1.60, .722), (2.7, .742), (2.7, -.2)], r=.02)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.006, .006), nose_k=.012, tail_k=.014, cabin_k=.012, marks=[
        hollow(box_front, SIDE, -.028, None, .034, .55), hollow(box_rear, SIDE, -.030, None, .034, .55),
        # The waist crease under the windows and the shallow dome of the bonnet.
        crest([(-1.55, .752), (-.60, .768), (.40, .776), (2.20, .786)], SIDE, .006, .10, .016, flank),
        crest([(.185, -1.80), (.225, -1.60), (.300, -.95)], TOP, .010, .12, .022, lambda p: (p[:, 1] > .6) * 1.0)])


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.24), (1.0, 1.45, 2.36), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .945) & (n[:, 1] > .2) & (v[:, 0] < .60))
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    # Dark panel with four round lamps and a pair of upright kidneys.
    s.inlet("panel", outline([(-.4, .664), (.640, .662), (.675, .645), (.700, .515), (.696, .503), (-.4, .503)], r=.012), FRONT, front, .040, "TRIM", "TRIM")
    s.inlet("slots", outline([(-.4, .318), (.255, .318), (.268, .272), (-.4, .272)], r=.004), FRONT, front, .050, "BLACK", "BODYPAINT")
    s.inlet("slots_low", outline([(-.4, .236), (.255, .236), (.268, .192), (-.4, .192)], r=.004), FRONT, front, .045, "BLACK", "BODYPAINT")
    s.inlet("fog", outline([(.505, .322), (.715, .322), (.715, .232), (.505, .232)], r=.008), FRONT, front, .022, "BLACK", "TRIM_GLOSS")
    s.patch("strip", outline([(-.4, .432), (.445, .432), (.445, .406), (-.4, .406)], r=.003), FRONT, front, "TRIM")
    s.patch("blink", outline([(.490, .450), (.640, .450), (.640, .385), (.490, .385)], r=.008), FRONT, front, "LIGHT_AMBER")
    side = right_side(.5, .1)
    s.patch("strip_front", outline([(-1.93, .432), (-1.655, .432), (-1.655, .406), (-1.93, .406)], r=.003), SIDE, side, "TRIM")
    s.lines([(outline([(-2.3, .496), (-1.60, .496), (-1.585, .485), (-1.585, .1)], open_end=True, r=.008), SIDE, side)])
    up = from_above(.5, .25)
    s.lines([(outline([(-.4, -1.948), (.62, -1.925), (.700, -1.860), (.733, -1.55), (.742, -1.20), (.736, -.80), (.60, -.815), (-.4, -.865)], open_end=True, r=.02), TOP, lambda v, n: up(v, n) & (v[:, 1] > .67))])
    s.inlet("scuttle", outline([(-.4, -.872), (.58, -.828), (.59, -.800), (-.4, -.840)], r=.006), TOP, up, .022, "BLACK", "TRIM_GLOSS")
    door = outline([(-.725, .270), (-.730, .45), (-.725, .72), (-.700, .86), (-.50, 1.6), (.470, 1.6), (.505, .88), (.505, .56), (.475, .38), (.425, .270)], r=.04)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < .89))
    s.lines([(outline([(-.95, .262), (.955, .262)], open_end=True), SIDE, right_side(.5, .2)), (outline([(1.60, .1), (1.60, .500), (1.62, .510), (2.4, .510)], open_end=True, r=.008), SIDE, lambda v, n: side(v, n) & (v[:, 2] < 2.10))])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.62) - .070, np.abs(b - .640) - .055), SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.72) & (n[:, 2] > .2)
    # Square lamps on both sides of the number plate.
    s.patch("lamp_rim", outline([(.330, .800), (.738, .800), (.738, .632), (.330, .632)], r=.008), FRONT, behind, "TRIM")
    s.take("tail_light", "lamp_rim", outline([(.342, .728), (.728, .728), (.728, .642), (.342, .642)], r=.005), FRONT, None, "TAILLIGHT")
    s.take("tail_amber", "lamp_rim", outline([(.548, .790), (.728, .790), (.728, .736), (.548, .736)], r=.005), FRONT, None, "LIGHT_AMBER")
    s.take("tail_white", "lamp_rim", outline([(.342, .790), (.540, .790), (.540, .736), (.342, .736)], r=.005), FRONT, None, "LENS_WHITE")
    s.inlet("plate_well", outline([(-.4, .800), (.300, .800), (.300, .632), (-.4, .632)], r=.008), FRONT, behind, .018, "TRIM", "TRIM")
    s.patch("strip_back", outline([(-.4, .428), (.755, .428), (.755, .402), (-.4, .402)], r=.003), FRONT, behind, "TRIM")
    s.patch("strip_side", outline([(1.67, .428), (2.14, .428), (2.14, .402), (1.67, .402)], r=.003), SIDE, side, "TRIM")
    s.patch("under", outline([(-.4, .215), (.60, .215), (.68, .185), (.98, .18), (.98, .05), (-.4, .05)], r=.01), FRONT, lambda v, n: (v[:, 2] > 1.72) & (n[:, 2] > -.1), "TRIM")
    boot = outline([(-.4, 1.60), (.54, 1.575), (.665, 1.60), (.690, 1.80), (.690, 2.4), (-.4, 2.4)], r=.03)
    s.lines([(boot, TOP, from_above(.84, .3)), (outline([(-.4, .580), (.80, .580)], open_end=True), FRONT, behind)])
    return s


def fittings(field):
    from ..cabin import turned
    from ..solid import tube
    half, whole = [], []
    face = lambda x, y: float(on_surface(field, [(x, y, -2.6)], (0, 0, 1), 0, 1.2)[0][2])
    # Horizontal bars, kidneys with upright bars, four lamps in chrome rings.
    for y in np.linspace(.522, .648, 8):
        q = on_surface(field, [(x, y, -2.6) for x in np.linspace(.145, .366, 6)], (0, 0, 1), 0, 1.2) + [0, 0, .022]
        half.append(sweep([(-.004, -.010), (.004, -.010), (.003, .008), (-.003, .008)], q, "TRIM_GLOSS", up=(0, 0, -1), sharp=50))
    from ..solid import smooth_path
    kidney = [(.012, .652), (.022, .672), (.122, .670), (.136, .652), (.140, .518), (.126, .498), (.026, .498), (.012, .516), (.012, .652)]
    ring = np.array([(x, y, face(x, min(y, .655)) - .006) for x, y in kidney])
    half.append(sweep([(-.008, -.010), (.008, -.010), (.008, .008), (0, .013), (-.008, .008)], ring, "CHROME", up=(0, 0, -1), sharp=60))
    half.append(block((.116, .150, .004), "BLACK", .002, 1, (.076, .584, face(.07, .58) + .024)))
    for k in range(6):
        half.append(block((.004, .150, .016), "TRIM_GLOSS", .0015, 1, (.028 + .0192 * k, .584, face(.07, .58) + .012)))
    for x, r in ((.440, .072), (.602, .072)):
        z = face(x, .584)
        yaw = rotation(y=180 - 5)
        half.append(placed(turned(lathe([(-.012, .001), (-.010, r * .95), (.030, r * .95)], "BLACK", 28, axis=2)), (x, .584, z + .004), yaw))
        half += lamp_unit((x, .584, z + .004), (.09, 0, -1), r * .80)
        half.append(placed(turned(lathe([(-.03, r), (.000, r), (.005, r * .97), (.004, r * .88), (-.004, r * .84)], "CHROME", 32, axis=2)), (x, .584, z + .004), yaw))
    for k in (-1, 1):
        whole += [block((.012, .040, .012), "BODYPAINT", .002, 1, (.072 * k, .295, -1.977)), block((.012, .040, .012), "BODYPAINT", .002, 1, (.072 * k, .214, -2.003))]
    c = on_surface(field, [(.610, .277, -2.6)], (0, 0, 1), 0, 1.2)
    half.append(placed(block((.185, .072, .016), "LIGHT_WHITE", .006, 2), c[0] + [0, 0, .014], rotation(y=-10)))
    half += mirror_unit((.850, .965, -.440), (.180, .110, .090), (.768, .900, -.52), shell="BODYPAINT", arm="BODYPAINT", toe=8)
    half += handle(field, .395, .735, material="TRIM", length=.13)
    whole += wiper(field, (-.42, -.80), (.14, -.66)) + wiper(field, (.12, -.80), (.60, -.60))
    # Stepped sill.
    q = on_surface(field, [(1.2, .200, z) for z in np.linspace(-.715, .83, 18)], (-1, 0, 0), 0, .7)
    half.append(sweep([(-.060, -.010), (-.056, .030), (.040, .022), (.056, -.004)], q, "BODYPAINT", up=(0, 1, 0), sharp=35))
    whole.append(block((.50, .110, .006), "LABEL_WHITE", .003, 1, (0, .715, 2.128)))
    half.append(block((.028, .016, .05), "BODYPAINT", .004, 2, (.12, .815, 2.140)))
    for x in (-.520, -.440):
        whole += pipe((x, .205, 2.230), .030, .20)
    whole.append(block((1.20, .120, .03), "TRIM", .004, 1, (0, .185, 1.95)))
    # Bridge wing on two broad feet.
    whole.append(wing([(x, 1.055, 1.955, .200, 5) for x in np.linspace(-.62, .62, 11)], "BODYPAINT", .12, .02))
    half.append(side_plate([(1.870, .890), (2.125, .890), (2.150, .945), (2.135, 1.068), (2.110, 1.080), (1.985, 1.068), (1.950, .975)], .610, .070, "BODYPAINT", .012))
    whole.append(tube([(-.02, 1.330, -.10), (-.02, 1.362, -.075), (-.02, 1.52, .10), (-.02, 1.60, .19)], [.011, .008, .0025, .002], "TRIM", 6, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .212, FZ, FT, .148), (RR, RW, .212, RZ, RT, .148), "mesh", lock=False, bolts_n=5, dishes=(.026, .030), caliper_material="CALIPER")


EYE = (-.34, 1.150, .280)
WHEEL_AT, WHEEL_TILT = (-.34, .905, -.185), 24


def cockpit(field):
    z, y = -.075, -.020
    # Angular dashboard whose middle leans towards the driver.
    dash = [(-.84, .900), (-.50, .945), (-.375, .955), (-.335, .945), (-.338, .87), (-.352, .80), (-.375, .79), (-.40, .70), (-.46, .66), (-.84, .64)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.82, 1.34), "floor": .19, "floor_x": .69, "belt": .878, "tunnel": (.105, .42), "back": 1.18, "face": -.34 + z,
        "pillar": [(.700, .875, -.68), (.650, .970, -.54), (.590, 1.090, -.37), (.535, 1.200, -.22), (.510, 1.255, -.14)], "pedals": (.33, -.68),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .70,
        "cluster": (.930 + y, -.345 + z, .370, .118), "dials": [(-.066, .002, .051, "GAUGE_SPEED", "speed", 260, 240), (.052, .002, .051, "GAUGE_FACE", "rpm", 8000, 240), (-.150, -.010, .026, "GAUGE_SMALL", None)], "lcd": (.142, -.006, .052, .050), "ring": "TRIM_GLOSS", "cowl_power": 4,
        "vents": [(-.055, .915 + y, -.330 + z, .100, .046), (.055, .915 + y, -.330 + z, .100, .046), (-.60, .885 + y, -.324 + z, .090, .046), (.60, .885 + y, -.324 + z, .090, .046)], "vent_ring": "TRIM",
        "keys": (0, .850 + y, -.338 + z, 6, .030, 8), "knobs": [(-.060, .800 + y, -.350 + z, .014, 12), (0, .800 + y, -.350 + z, .014, 12), (.060, .800 + y, -.350 + z, .014, 12)],
        "strip": [(.838 + y, .006, "STRIPE")], "strip_x": (.14, .56), "strip_z": -.340 + z,
        "console": [(-.46, .600), (-.34, .545), (-.14, .515), (.12, .505), (.34, .505)], "shifter": (-.155, "ball"), "controls": [(-.270, -.03, "button"), (-.270, .03, "red")], "brake_lever": .08,
        "hip": (-.34, .420, .275), "racing_seats": True, "seat_back": "LEATHER", "cloth": "SEAT_ACCENT", "cloth_edge": "LEATHER", "bench": (.410, .90), "door": (-.54, .36), "pillar_z": .44, "visor": (1.290, -.010, 8), "mirror": ((0, 1.215, -.120), (.22, .055), (6, -14), (0, .06, -.02)),
        "wheel": "round", "wheel_radius": .188, "grip": "LEATHER", "belts": "BELT"})


PICTURES = {"tread": "road", "tyre": ("VARGO", "225/45 R16  225/45 R16"), "gauge": textures.dial(8000, 1000, 250, 7250, "1/min x1000", digits=1000, name="C3 87", face=(14, 14, 15)), "gauge_speed": textures.dial(260, 20, 10, None, "km/h", face=(14, 14, 15)), "gauge_small": textures.dial(4, 1, .5, None, "", size=256, sweep=180, face=(14, 14, 15)), "badge": textures.badge("KESTRA", "K", (18, 60, 110), (212, 214, 218), shape="round"), "script": textures.script("C3 87", (200, 203, 208), (256, 64))}
LOOK = {"BODYPAINT": ((.50, .008, .008), .0, .16), "RIM": ((.55, .55, .56), .85, .26), "STRIPE": ((.10, .22, .60), 0, .6), "CALIPER": ((.16, .16, .17), .6, .4), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.12, .12, .13), 0, .8), "SEAT_ACCENT": ((.055, .058, .066), 0, .95), "SATIN_TRIM": ((.36, .36, .38), .9, .32)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=.78, rear_wheel_inertia=.80, mass=1275, front_share=.525, cg_height=.485,
    body_inertia=[1590, 1690, 390], collision_size=[1.62, .66, 4.12], spring=[33000, 33000, 34000, 34000], damper=[3200, 3200, 3150, 3150], arb=[17000, 11000], static_camber=[-1.4, -1.8], camber_gain=[-13, -17], roll_center=[.05, .11], torsional_stiffness=13000, unsprung_mass=[31, 34],
    gears=[3.72, 2.40, 1.77, 1.26, 1.00], final_drive=3.25, efficiency=.91, upshift_time=.18, downshift_time=.19, engine_inertia=.085, idle_rpm=900, redline_rpm=7250, rpm_points=[850, 2000, 3000, 4000, 4750, 5500, 6250, 6900, 7250, 7500], torque_points=[125, 180, 207, 228, 240, 235, 225, 218, 200, 150],
    clutch_capacity=440, engine_pumping_nm=30, drive="RWD", diff_power=.40, diff_coast=.25, diff_preload=40,
    brake_total=10600, brake_front=.62, asphalt_mu=1.14, curb_mu=1.00, load_sensitivity=.085, reference_load=3150, front_lat_grip=1.02, rear_lat_grip=1.015, rear_long_grip=1.02, axle_peak_slip=[.142, .150], axle_slide=[.960, .980], peak_slip_ratio=.135, front_relaxation=.26, rear_relaxation=.29,
    steering_lock_deg=39, aero_body_area=.62, aero_front_area=.08, aero_rear_area=.16, aero_side_area=1.7)

EMBLEMS = [("BADGE_DECAL", (0, .75, -1.905), (0, .9, -.4), .070, 0), ("SCRIPT_DECAL", (.30, .845, 2.3), (0, 0, 1), .12, 0), ("BADGE_DECAL", (0, .858, 2.3), (0, .1, 1), .060, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.258, -.15, .86), lid=(.76, -1.55, .50), lid2=(.84, -1.10, .46), nose=(.460, -2.2, .001), nose_way=(0, .1, -1), mouth=(.250, -2.2, .001), bumper=(.60, .345, -2.0, .001), arch=(.80, .77, -1.2825, .22), behind=(.84, .600, -.86, .001), behind2=(.84, .39, -.86, .15),
    number=(.605, -.52, .24), door=(.635, .02, .52), top=(.822, -.06, .48), low=(.400, .0, .60), skirt=(.205, 0, .52), window=(1.080, .84, .28, 0), roof=(1.355, .45, .44), rail=(.575, 1.318, .35, .48), flank=(.62, .68, .20), flank2=(.86, .82, .001), haunch=(.80, .845, 1.55, .28), corner=(.300, 1.90, .28),
    glass=(1.225, 1.24, .62), deck=(.930, 1.78, .60), tail=(.550, 2.3, .001), plate=(.715, 2.35, .40), tail_side=(.55, .320, 2.4, .24), wing=(1.08, 2.0, .80), endplate=(.66, .965, 2.0, .15), mirror=(.865, .955, -.565, .12)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("nose", "front bumper above the black strip", "8:1", [((0, .462, -2.3), (0, .1, -1), .30, 0)]),
    ("lip", "front spoiler beside the slots, both sides", "4:1", [((.35, .255, -2.3), (0, 0, -1), .16, 0)], "both"),
    ("bumper-side", "front bumper before the wheel, both sides", "4:1", [((.84, .300, -1.80), (1, 0, -.2), .22, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .495, .0), (1, 0, 0), .40, 0)], "both"),
    ("flare-front", "front flare before the door, both sides", "1:1", [((.86, .610, -.862), (1, 0, 0), .13, 0)], "both"),
    ("flare-rear", "rear flare behind the wheel, both sides", "4:1", [((.86, .610, 1.93), (1, 0, 0), .24, 0)], "both"),
    ("tail-low", "rear bumper, middle", "8:1", [((0, .325, 2.4), (0, 0, 1), .44, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.56, .84, -1.30), (.1, 1, -.15), .20, 0)], "both"),
]
