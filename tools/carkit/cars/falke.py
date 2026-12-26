"""Falke G8 Sport: five-door hot hatch with front-wheel drive and a turbo four. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, mirror_unit, pipe, side_plate, slats, wing, wiper

NAME, KEY, SOUND = "Falke G8 Sport", "falke-g8-sport", "fourturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 14
FZ, RZ = -1.315, 1.315
FR = RR = .326
FT, RT = .765, .755
FW, RW = .235, .235
WHEELS = ((FZ, FR, .347, .98), (RZ, RR, .347, .98))

SCREEN = outline([(-.4, 1.015), (.42, 1.022), (.65, 1.045), (.712, 1.075), (.665, 1.220), (.595, 1.355), (.51, 1.395), (.28, 1.412), (-.4, 1.416)], r=.05)
WINDOW = outline([(-.68, 1.052), (-.50, 1.140), (-.22, 1.275), (.02, 1.355), (.25, 1.388), (.70, 1.392), (1.12, 1.365), (1.40, 1.300), (1.50, 1.215), (1.43, 1.130), (1.22, 1.090), (.50, 1.070)], r=.016)
PILLARS = [outline([(.250, .8), (.335, .8), (.320, 1.6), (.235, 1.6)]), outline([(1.105, .8), (1.150, .8), (1.170, 1.6), (1.125, 1.6)])]
SCREEN_BACK, SCREEN_LOW = .15, .97
REAR = outline([(-.4, 1.115), (.48, 1.115), (.560, 1.145), (.545, 1.240), (.505, 1.335), (-.4, 1.350)], r=.03)


def shape():
    lower = lower_body([
        (-2.35, .15, .62, .79, .19, .820, .34, .820, .54, .69, .720, .745),
        (-2.00, .15, .68, .85, .19, .870, .36, .865, .60, .72, .800, .840),
        (-1.65, .15, .69, .865, .19, .885, .38, .875, .64, .73, .860, .900),
        (-1.315, .15, .69, .865, .19, .885, .40, .875, .68, .735, .900, .942),
        (-.90, .15, .71, .845, .19, .845, .40, .842, .70, .74, .935, .990),
        (-.45, .15, .73, .842, .19, .838, .40, .840, .71, .755, .960, 1.020),
        (.0, .15, .75, .842, .19, .838, .40, .842, .72, .765, .980, 1.030),
        (.50, .15, .75, .848, .19, .842, .40, .850, .73, .77, .995, 1.040),
        (.95, .15, .73, .860, .20, .862, .42, .868, .745, .77, 1.010, 1.050),
        (1.315, .16, .70, .868, .21, .882, .44, .875, .755, .765, 1.020, 1.060),
        (1.70, .19, .68, .855, .26, .872, .46, .865, .750, .755, 1.020, 1.060),
        (2.25, .24, .64, .81, .32, .820, .50, .820, .720, .73, 1.000, 1.050)], crown=2.8, edge=.35)
    fender = tubes([(.65, .630, -1.95, .155), (.685, .690, -1.62, .183), (.695, .712, -1.30, .195), (.680, .75, -.92, .165), (.66, .80, -.45, .13)])
    haunch = tubes([(.665, .86, .55, .12), (.680, .820, .95, .165), (.690, .790, 1.32, .197), (.685, .770, 1.68, .184), (.65, .76, 1.95, .155)])
    front = nose_face([(.05, -2.06), (.16, -2.14), (.30, -2.18), (.46, -2.19), (.60, -2.175), (.72, -2.135), (.80, -2.06), (.90, -1.85), (1.02, -1.4)], .36, 2.6, .88)
    rear = tail_face([(.10, 1.92), (.24, 2.03), (.40, 2.09), (.55, 2.10), (.70, 2.065), (.85, 2.055), (.98, 2.045), (1.08, 2.01), (1.2, 1.9)], .24, 2.6, .88)
    cabin = cabin_body([
        (-1.04, .950, .72, .010, .77, .900), (-.78, 1.070, .70, .020, .77, .975), (-.42, 1.250, .655, .040, .768, 1.000), (-.10, 1.385, .615, .050, .762, 1.015),
        (.15, 1.445, .600, .052, .757, 1.022), (.50, 1.462, .595, .054, .752, 1.030), (.90, 1.452, .590, .056, .744, 1.040), (1.30, 1.422, .580, .056, .732, 1.050), (1.58, 1.375, .565, .052, .715, 1.055), (1.80, 1.225, .55, .04, .70, 1.055), (1.93, 1.100, .53, .03, .68, 1.04), (2.02, .990, .48, .02, .62, .98)],
        front=(.14, .7, .30), rear=(1.30, .6, .13), rail=.35, crown=3.0)

    def before(p, d):
        # A sharp line from lamp to lamp under the handles, a folded sill.
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        side = np.clip((x - .55) / .1, 0, 1) * smooth_step((z + 1.9) / .3) * (1 - smooth_step((z - 1.85) / .15))
        line = .800 + .030 * z / 1.3
        d = d + .013 * side * smooth_step((line - y) / .012) * smooth_step((y - .45) / .30)
        k = smooth_step((z + .95) / .2) * (1 - smooth_step((z - .75) / .25)) * np.clip((x - .55) / .1, 0, 1)
        d = d + .014 * k * np.clip(1 - np.abs(y - .40) / .10, 0, 1)
        crease = np.exp(-((x - .40 - .10 * (z + 1.6)) / .045) ** 2) * smooth_step((z + 2.05) / .4) * (1 - smooth_step((z + 1.0) / .3)) * np.clip((y - .7) / .08, 0, 1)
        return d - .010 * crease

    return whole_body(lower, [(fender, .045), (haunch, .05)], front, rear, cabin, WHEELS, lips=(.012, .012), before=before, nose_k=.05, tail_k=.035)


LAMP, LAMP_WAY = (.600, .735, -2.030), (.36, .28, -.88)
LAMP_LINE = [(.215, .020), (.060, .036), (-.110, .050), (-.200, .046), (-.215, .015), (-.165, -.030), (-.050, -.052), (.080, -.050), (.200, -.030)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.02, 1.6, 2.25), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, FRONT, where=lambda v, n: (v[:, 2] > 1.5) & (n[:, 2] > .2))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.010), .36)
    front = lambda v, n: (v[:, 2] < -1.65) & (n[:, 2] < .1)
    s.inlet("grille", outline([(-.4, .735), (.375, .728), (.385, .700), (-.4, .692)], r=.004), FRONT, front, .020, "MESH", "TRIM_GLOSS")
    # One wide lower opening that ends in points under the lamps.
    s.patch("mask", outline([(-.4, .540), (.52, .540), (.800, .575), (.825, .540), (.770, .330), (.700, .255), (-.4, .245)], r=.020), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .515), (.51, .515), (.745, .540), (.765, .520), (.715, .345), (.665, .280), (-.4, .272)], r=.016), FRONT, front, .060, source="mask")
    s.patch("lip", outline([(-.4, .205), (.72, .205), (.88, .225), (.95, .04), (-.4, .04)], r=.01), FRONT, front, "TRIM_GLOSS")
    up = from_above(.55, .25)
    lid = outline([(-.4, -2.06), (.42, -2.02), (.54, -1.92), (.62, -1.60), (.680, -1.10), (.690, -.88), (-.4, -1.02)], r=.03)
    s.lines([(lid, TOP, up)])
    where = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.38)
    door = outline([(-.66, .25), (-.73, .50), (-.73, .84), (-.66, 1.04), (-.30, 1.55), (.275, 1.55), (.292, 1.06), (.300, .60), (.270, .25)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=where)
    s.gap(["paint", "side"], outline([(.285, .252), (.830, .252), (.880, .42), (.940, .62), (1.07, .86), (1.135, 1.08), (1.155, 1.55)], open_end=True), SIDE, .0045, where=where)
    side = right_side(.5, .1)
    s.patch("sill", outline([(-.95, .05), (-.95, .222), (.95, .230), (.95, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "TRIM_GLOSS")
    s.lines([(outline([(-1.62, .74), (-1.74, .60), (-2.4, .575)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.64, .80), (1.74, .64), (2.4, .62)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.42), np.abs(b - .930)) - .066, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.65) & (n[:, 2] > .12)
    lens = outline([(.415, .925), (.62, .945), (.76, .950), (.810, .940), (.808, .850), (.78, .835), (.66, .830), (.59, .868), (.42, .880)], r=.010)
    s.patch("lamp_rim", lens, FRONT, behind, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.007)
    s.inlet("plate_well", outline([(-.4, .570), (.275, .570), (.300, .445), (-.4, .440)], r=.012), FRONT, behind, .016, "BODYPAINT", "BODYPAINT")
    s.patch("under", outline([(-.4, .370), (.55, .370), (.72, .345), (.86, .37), (.95, .05), (-.4, .05)], r=.03), FRONT, lambda v, n: (v[:, 2] > 1.65) & (n[:, 2] > -.1), "TRIM_GLOSS")
    s.lines([(outline([(-.4, .620), (.52, .620), (.640, .66), (.700, .86), (.690, 1.05), (.640, 1.30)], open_end=True), FRONT, behind)])
    # Glass-black roof.
    s.patch("roof", outline([(-.4, -.02), (.46, .02), (.53, .12), (.53, .62), (.47, .68), (-.4, .70)], r=.05), TOP, lambda v, n: (v[:, 1] > 1.35) & (n[:, 1] > .7), "TRIM_GLOSS")
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.225), (.46, -2.205), (.74, -2.09), (.880, -1.88), (.890, -1.70)], .152, .012, -1.50))
    # Red line above the slim grille that runs into the lamps, light bar below it.
    q = on_surface(field, [(x, .748, -2.6) for x in np.linspace(0, .39, 9)], (0, 0, 1), 0, 1.2)
    half.append(sweep([(-.004, -.004), (.004, -.004), (.004, .004), (-.004, .004)], q, "STRIPE", up=(0, 1, 0)))
    q = on_surface(field, [(x, .684, -2.6) for x in np.linspace(.055, .39, 9)], (0, 0, 1), 0, 1.2)
    half.append(sweep([(-.003, -.003), (.003, -.003), (.003, .003), (-.003, .003)], q, "LIGHT_WHITE", up=(0, 1, 0)))
    # Five honeycomb fog lamps a side.
    half += lamp_blocks(field, (.600, .415, -2.4), (.12, 0, -1), [(-.062, .024), (0, .024), (.062, .024), (-.031, -.022), (.031, -.022)], (.034, .024), deep=.020, r=.010)
    whole += slats((-.46, .315, -2.135), (.46, .475, -2.145), 3, .012, "TRIM_GLOSS", 5, bow=.04)
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .014), (.72, .036), (0, .040))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.120, .012), (-.055, -.004), (.010, -.012)], (.044, .036), deep=.024, r=.012)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(.195, -.004), (.060, .018), (-.090, .034), (-.180, .034)], size=.005, deep=.009))
    half += mirror_unit((.930, 1.115, -.610), (.200, .125, .090), (.77, 1.055, -.60), shell="TRIM_GLOSS", arm="TRIM_GLOSS", toe=8)
    half += handle(field, .16, .885, length=.17) + handle(field, .98, .905, length=.17)
    whole += wiper(field, (-.44, -.90), (.24, -.74)) + wiper(field, (.22, -.97), (.62, -.60))
    # Roof spoiler with side blades and a wiper on the rear window.
    whole.append(wing([(x, 1.412 - .050 * (abs(x) / .57) ** 3, 1.480 - .03 * (x / .57) ** 2, .285, -3) for x in np.linspace(-.57, .57, 17)], "BODYPAINT", .09, .02))
    whole.append(block((.30, .012, .008), "TAILLIGHT", .003, 1, (0, 1.416, 1.760)))
    whole.append(block((.94, .010, .05), "TRIM_GLOSS", .003, 1, (0, 1.386, 1.70), rotation(x=4)))
    a = on_surface(field, [(0, 1.125, 2.6), (.10, 1.14, 2.6), (.30, 1.17, 2.6)], (0, 0, -1), 0, 1.4) + [0, .008, .010]
    from ..solid import tube
    whole.append(tube(a, .006, "TRIM", 6, smooth=False))
    whole.append(block((.075, .032, .020), "TRIM", .008, 2, a[0]))
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .505, 2.088)))
    for x in (.555, ):
        half += pipe((x, .275, 2.085), .050, .18)
    a, b = tail_floor(1.66, 2.06, .160, .300, .46, (.12, .28, .42))
    half, whole = half + a, whole + b
    half.append(side_plate([(-1.88, .152), (-1.68, .152), (-1.66, .24), (-1.76, .235)], .885, .008, "TRIM_GLOSS", .002))
    whole.append(tube([(0, 1.440, 1.32), (0, 1.49, 1.43)], [.013, .003], "TRIM_GLOSS", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .178), (RR, RW, .243, RZ, RT, .155), "turbine", lock=False, bolts_n=5, dishes=(.020, .022))


EYE = (-.365, 1.250, .165)
WHEEL_AT, WHEEL_TILT = (-.365, 1.005, -.300), 25


def cockpit(field):
    z, y = -.190, .078
    dash = [(-.82, .900), (-.50, .950), (-.37, .952), (-.335, .930), (-.335, .87), (-.350, .855), (-.355, .79), (-.40, .77), (-.42, .69), (-.48, .64), (-.82, .62)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.98, 1.72), "floor": .20, "floor_x": .73, "belt": 1.035, "tunnel": (.105, .46), "back": 1.42, "face": -.34 + z, "upper": "HEADLINER",
        "pillar": [(.755, 1.045, -.74), (.722, 1.115, -.60), (.688, 1.205, -.41), (.650, 1.305, -.19), (.618, 1.375, .00)], "pedals": (.38, -.80),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .76,
        "cluster": (.930 + y, -.345 + z, .310, .118), "dials": [(-.094, 0, .046, "GAUGE_SPEED", "speed", 320, 240), (.094, 0, .046, "GAUGE_FACE", "rpm", 8000, 240)], "lcd": (0, 0, .084, .070), "ring": "TRIM_GLOSS", "cowl_power": 5,
        "screen": (.05, .920 + y, -.322 + z, .215, .120, -8, 6), "vents": [(-.060, .815 + y, -.340 + z, .105, .032), (.060, .815 + y, -.340 + z, .105, .032), (-.65, .900 + y, -.322 + z, .100, .038), (.65, .900 + y, -.322 + z, .100, .038)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .745 + y, -.400 + z, 5, .030, 15), "knobs": [],
        "strip": [(.898 + y, .040, "TRIM_GLOSS"), (.872 + y, .005, "STRIPE")], "strip_x": (.16, .59), "strip_z": -.332 + z,
        "console": [(-.63, .670), (-.50, .630), (-.30, .610), (.00, .600), (.24, .600)], "shifter": (-.310, "selector"), "controls": [(-.225, -.045, "button"), (-.225, 0, "button"), (-.225, .045, "red")], "cups": -.13, "armrest": (.12, .24),
        "hip": (-.365, .540, .160), "racing_seats": True, "seat_back": "LEATHER", "cloth": "PLAID", "cloth_edge": "ALCANTARA", "bench": (.530, .96), "door": (-.62, .24), "pillar_z": .30, "visor": (1.390, .020, 10), "mirror": ((0, 1.320, -.215), (.24, .064), (6, -14), (0, .06, -.02)),
        "wheel": "flat", "wheel_radius": .180, "grip": "LEATHER", "belts": "BELT"})


def plaid(size=256):
    """Checked seat cloth, our own pattern."""
    from PIL import Image
    a = np.zeros((size, size, 3), float) + (52, 53, 56)
    t = np.arange(size) * 4 / size % 1
    for low, high, colour, strength in ((.10, .42, (150, 152, 156), .45), (.55, .60, (190, 26, 26), .8), (.72, .92, (14, 14, 15), .6)):
        band = ((t > low) & (t < high)).astype(float) * strength * .5
        for k in (band[:, None], band[None, :]):
            a = a * (1 - k[..., None]) + np.array(colour) * k[..., None]
    return Image.fromarray(a.astype("uint8"))


PICTURES = {"tread": "road", "tyre": ("VARGO", "235/35 R19"), "plaid": plaid(), "gauge": textures.dial(8000, 1000, 250, 6500, "x1000/min", face=(8, 9, 12), digits=1000), "gauge_speed": textures.dial(320, 40, 20, None, "km/h", face=(8, 9, 12)), "badge": textures.badge("FALKE", "F", (18, 18, 20), (214, 216, 220), shape="round"), "script": textures.script("G8 SPORT", (200, 203, 208), (512, 64))}
LOOK = {"BODYPAINT": ((.50, .010, .014), .10, .18), "RIM": ((.42, .42, .44), .9, .26), "RIM_SECOND": ((.02, .02, .022), .5, .3), "STRIPE": ((.62, .012, .015), 0, .5), "CALIPER": ((.60, .012, .012), .1, .3), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.62, .02, .02), 0, .8), "SATIN_TRIM": ((.25, .25, .26), .85, .3)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.05, rear_wheel_inertia=1.00, mass=1535, front_share=.61, cg_height=.525,
    body_inertia=[2080, 2230, 560], collision_size=[1.74, .72, 4.15], spring=[44000, 44000, 42000, 42000], damper=[4100, 4100, 3600, 3600], arb=[20000, 30000], static_camber=[-1.4, -1.6], camber_gain=[-13, -14], roll_center=[.06, .12], torsional_stiffness=28000, unsprung_mass=[40, 36],
    gears=[3.40, 2.30, 1.58, 1.15, .91, .74], final_drive=3.94, efficiency=.91, upshift_time=.09, downshift_time=.10, engine_inertia=.13, idle_rpm=780, redline_rpm=6700, rpm_points=[780, 1500, 2000, 3000, 4000, 5000, 5600, 6300, 6700, 6900], torque_points=[150, 270, 330, 345, 345, 340, 318, 280, 245, 190],
    turbos=[{"max_boost": .20, "wastegate": .20, "reference_rpm": 2300, "gamma": 2.4, "lag_up": .989, "lag_down": .980}], clutch_capacity=720, engine_pumping_nm=28, drive="FWD", diff_power=.42, diff_coast=.10, diff_preload=30,
    brake_total=12900, brake_front=.68, asphalt_mu=1.15, curb_mu=1.00, load_sensitivity=.085, reference_load=3800, front_lat_grip=1.03, rear_lat_grip=1.02, front_long_grip=1.06, axle_peak_slip=[.128, .120], axle_slide=[.94, .94], peak_slip_ratio=.12, front_relaxation=.26, rear_relaxation=.26,
    steering_lock_deg=36, aero_body_area=.67, aero_front_area=.06, aero_rear_area=.16, aero_side_area=1.9)

EMBLEMS = [("BADGE_DECAL", (0, .640, -2.2), (0, .05, -1), .090, 0), ("BADGE_DECAL", (0, .955, 2.06), (0, .1, 1), .085, 0), ("SCRIPT_DECAL", (0, .840, 2.07), (0, 0, 1), .22, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.348, -.16, .90), lid=(.91, -1.62, .56), lid2=(.98, -1.22, .50), nose=(.592, -2.19, .001), nose_way=(0, .05, -1), mouth=(.355, -2.2, .20), bumper=(.62, .635, -2.08, .20), arch=(.87, .885, -1.30, .22), behind=(.88, .70, -.84, .001), behind2=(.88, .60, -.84, .001),
    number=(.64, -.52, .29), door=(.66, -.09, .42), top=(.985, -.20, .56), low=(.300, -.20, .56), skirt=(.198, 0, .30), window=(1.165, 1.28, .001, -6), roof=(1.46, 1.00, .50), rail=(.640, 1.415, .55, .50), flank=(.62, .76, .24), flank2=(.985, .72, .42), haunch=(.86, .985, 1.68, .28), corner=(.70, 1.84, .20),
    glass=(1.305, 1.72, .66), glass_way=(0, .55, .83), deck=(1.05, 2.02, .001), tail=(.740, 2.08, .60), plate=(.505, 2.12, .40), tail_side=(.68, .52, 2.05, .20), mirror=(.93, 1.115, -.69, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("nose", "front bumper beside the badge, both sides", "4:1", [((.24, .610, -2.2), (.05, .05, -1), .26, 0)], "both"),
    ("wing-back", "front wing behind the wheel, both sides", "4:1", [((.88, .655, -.835), (1, 0, 0), .15, 0)], "both"),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.52, .97, -1.42), (.1, 1, -.15), .18, 0)], "both"),
    ("window", "rear side window, both sides", "4:1", [((.72, 1.215, 1.27), (1, .35, .05), .17, -4)], "both"),
    ("window-rear-door", "rear door window, both sides", "4:1", [((.72, 1.200, .72), (1, .35, 0), .34, 0)], "both"),
    ("door-rear", "rear door, lower field, both sides", "4:1", [((1, .440, .56), (1, 0, 0), .36, 0)], "both"),
    ("spoiler", "roof spoiler, upper side", "8:1", [((0, 1.45, 1.62), (0, 1, 0), .70, 0)]),
    ("tailgate", "tailgate below the window, both sides", "4:1", [((.42, 1.065, 2.0), (0, .6, .8), .20, 0)], "both"),
]
