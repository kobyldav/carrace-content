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

SCREEN = outline([(-.4, 1.012), (.45, 1.006), (.70, .990), (.748, .998), (.712, 1.12), (.664, 1.26), (.622, 1.365), (.592, 1.392), (.30, 1.418), (-.4, 1.414)], r=.018)
WINDOW = outline([(-.72, .978), (-.64, 1.075), (-.47, 1.205), (-.28, 1.305), (-.06, 1.362), (.25, 1.386), (.70, 1.384), (1.10, 1.360), (1.235, 1.335), (1.345, 1.145), (1.295, 1.088), (1.05, 1.066), (.20, 1.034), (-.40, 1.000)], r=.014)
PILLARS = [outline([(.268, .8), (.372, .8), (.432, 1.6), (.328, 1.6)]), outline([(1.038, .8), (1.072, .8), (1.200, 1.6), (1.166, 1.6)])]
SCREEN_BACK, SCREEN_LOW = .15, .95
REAR = outline([(-.4, 1.040), (.50, 1.045), (.590, 1.072), (.572, 1.190), (.525, 1.322), (-.4, 1.342)], r=.03)


def shape():
    z = [-2.35, -2.10, -1.85, -1.60, -1.315, -.90, -.45, .0, .50, .95, 1.315, 1.65, 1.95, 2.30]
    lower = lines_body(
        z, (0, .13),
        ([.62, .68, .72, .74, .74, .75, .76, .76, .76, .75, .74, .72, .68, .62], [.13, .13, .13, .13, .14, .14, .14, .14, .14, .14, .15, .17, .19, .21]),
        ([.82, .860, .870, .872, .876, .865, .858, .858, .858, .862, .872, .866, .84, .80], [.18, .18, .18, .18, .19, .19, .19, .19, .19, .19, .20, .22, .24, .26]),
        ([.83, .872, .882, .884, .890, .880, .872, .872, .874, .880, .890, .882, .85, .81], [.33, .34, .36, .38, .42, .40, .40, .40, .40, .41, .43, .43, .43, .42]),
        ([.82, .865, .880, .884, .894, .890, .884, .884, .886, .892, .896, .886, .852, .81], [.52, .54, .57, .61, .665, .68, .69, .69, .69, .69, .68, .67, .66, .66]),
        ([.78, .820, .845, .862, .880, .882, .880, .880, .881, .884, .882, .866, .825, .78], [.645, .690, .755, .800, .830, .845, .855, .862, .868, .872, .874, .870, .86, .85]),
        ([.70, .745, .780, .805, .822, .830, .834, .836, .837, .837, .832, .815, .775, .73], [.700, .755, .830, .880, .915, .935, .955, .970, .985, 1.000, 1.010, 1.010, 1.00, .99]),
        ([.60, .635, .660, .690, .715, .735, .750, .755, .757, .755, .745, .725, .68, .63], [.725, .790, .882, .938, .968, .985, 1.005, 1.020, 1.035, 1.050, 1.055, 1.045, 1.03, 1.02]),
        ([.38, .40, .42, .44, .46, .48, .50, .50, .50, .50, .50, .48, .46, .44], [.732, .806, .908, .964, .998, 1.020, 1.035, 1.045, 1.055, 1.065, 1.070, 1.06, 1.045, 1.03]),
        (0, [.738, .815, .920, .978, 1.012, 1.034, 1.045, 1.055, 1.065, 1.075, 1.080, 1.07, 1.055, 1.04]))
    front = nose_face([(.10, -2.05), (.17, -2.085), (.24, -2.115), (.34, -2.145), (.46, -2.178), (.55, -2.182), (.62, -2.165), (.68, -2.140), (.76, -2.130), (.82, -2.02), (1.0, -1.90)], .19, 3.2, .92)
    rear = tail_face([(.10, 1.94), (.24, 2.04), (.36, 2.085), (.50, 2.100), (.60, 2.086), (.68, 2.058), (.80, 2.052), (.95, 2.035), (1.03, 2.012), (1.18, 1.910), (1.33, 1.800), (1.6, 1.62)], .30, 2.6, .90)
    cabin = cabin_body([
        (-1.12, .960, .735, .008, .775, .880), (-.85, 1.120, .715, .018, .775, .945), (-.55, 1.300, .665, .034, .772, .965), (-.28, 1.415, .625, .046, .768, .980),
        (.05, 1.466, .604, .052, .764, .995), (.50, 1.476, .600, .054, .760, 1.010), (.90, 1.468, .596, .054, .752, 1.020), (1.30, 1.440, .588, .052, .740, 1.030), (1.60, 1.402, .576, .046, .725, 1.035), (1.755, 1.352, .562, .042, .71, 1.035), (1.88, 1.192, .55, .035, .695, 1.03), (2.00, 1.030, .53, .025, .67, 1.00), (2.07, .930, .48, .02, .62, .92)],
        front=(.14, .7, .30), rear=(1.40, .6, .12), rail=.32, crown=3.0)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .66) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .62) * 1.0
    # Field below the handles that is drawn in towards a folded sill.
    press = outline([(-.92, .50), (-.80, .74), (-.30, .775), (.50, .785), (.93, .785), (.90, .52), (.70, .33), (-.75, .31)], r=.06)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.014, .014), nose_k=.028, tail_k=.055, cabin_k=.020, marks=[
        hollow(press, SIDE, .013, None, .13), arch(FZ, FR, .385, .014, .050, flank), arch(RZ, RR, .385, .014, .050, flank),
        # The straight line from lamp to lamp through the handles, the folds of the bonnet and the fold of the bumper.
        crest([(-1.50, .822), (-1.25, .832), (-.40, .852), (.60, .872), (1.60, .885), (2.00, .880)], SIDE, .012, .16, .035, flank),
        crest([(.34, -2.10), (.44, -1.75), (.52, -1.35), (.58, -1.00)], TOP, .010, .10, .045, top)])


LAMP, LAMP_WAY = (0.7117, 0.7208, -1.9284), (0.62, 0.25, -0.74)
LAMP_LINE = [(0.272, -0.011), (0.206, 0.021), (-0.063, 0.037), (-0.252, 0.069), (-0.240, 0.035), (-0.208, -0.007), (-0.148, -0.049), (-0.026, -0.057), (0.035, -0.041), (0.183, -0.028)]

LAMP_EYES = [(0.056, 0.003), (-0.118, 0.013)]
LAMP_DAY = [(0.244, -0.010), (0.150, -0.009), (0.100, -0.025), (0.030, -0.035), (-0.026, -0.035), (-0.065, -0.041), (-0.140, -0.035), (-0.216, 0.037)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.02, 1.6, 2.25), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, FRONT, where=lambda v, n: (v[:, 2] > 1.6) & (n[:, 2] > .2))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.010), .36)
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    # A slim black band from lamp to lamp, a wide mouth and a black bow around it on each side.
    s.patch("band", outline([(-.4, .756), (.54, .768), (.80, .808), (.885, .828), (.870, .806), (.70, .775), (.50, .702), (.46, .692), (-.4, .686)], r=.006), FRONT, front, "TRIM_GLOSS")
    s.inlet("mouth", outline([(-.4, .480), (.24, .482), (.488, .508), (.600, .538), (.765, .545), (.808, .505), (.838, .388), (.805, .335), (.640, .300), (.493, .275), (-.4, .240)], r=.022), FRONT, front, .055, "MESH", "TRIM_GLOSS")
    s.patch("bow", outline([(.590, .566), (.686, .598), (.815, .612), (.850, .585), (.874, .500), (.886, .370), (.870, .318), (.759, .276), (.518, .236), (.518, .242), (.764, .300), (.850, .345), (.862, .390), (.842, .520), (.806, .582), (.688, .582)], r=.004), FRONT, lambda v, n: (v[:, 2] < -1.86) & (n[:, 2] < .1), "TRIM_GLOSS")
    s.patch("lip", outline([(-.4, .175), (.46, .205), (.688, .232), (.92, .245), (.95, .04), (-.4, .04)], r=.01), FRONT, front, "TRIM_GLOSS")
    # Bonnet joint: over the lamps and along the top of the wings.
    s.lines([(outline([(-.4, .770), (.54, .782), (.70, .806)], open_end=True), FRONT, front), (outline([(.700, -2.02), (.765, -1.86), (.788, -1.72), (.803, -1.50), (.795, -1.18), (.755, -1.00), (.66, -.90)], open_end=True, r=.03), TOP, from_above(.60, .15))])
    # Black and red flash behind the front wheel.
    s.patch("flash_rim", outline([(-1.095, .856), (-.905, .862), (-.920, .824), (-1.055, .820)], r=.003), SIDE, right_side(.6, 0), "TRIM_GLOSS")
    s.take("flash", "flash_rim", outline([(-1.050, .840), (-.918, .845), (-.926, .831), (-1.040, .828)], r=.002), SIDE, None, "STRIPE")
    where = lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.375)
    door = outline([(-.80, .275), (-.865, .42), (-.870, .62), (-.880, .84), (-.80, .98), (-.40, 1.60), (.392, 1.60), (.340, 1.03), (.300, .86), (.250, .62), (.240, .275)], r=.03)
    s.gap(["paint", "side"], door, SIDE, .0045, where=where)
    s.gap(["paint", "side"], outline([(.262, .278), (.840, .278), (.905, .42), (.985, .66), (1.085, .88), (1.148, 1.07), (1.250, 1.60)], open_end=True, r=.02), SIDE, .0045, where=where)
    side = right_side(.5, .1)
    s.patch("sill", outline([(-1.00, .05), (-1.00, .225), (1.00, .240), (1.00, .05)]), SIDE, lambda v, n: v[:, 0] > .2, "TRIM_GLOSS")
    s.lines([(outline([(-1.60, .800), (-1.45, .745)], open_end=True), SIDE, right_side(.5, .05)), (outline([(1.62, .72), (1.72, .655), (2.4, .640)], open_end=True), SIDE, side)])
    s.gap("paint", lambda a, b: np.maximum(np.abs(a - 1.42), np.abs(b - .950)) - .062, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.55) & (n[:, 2] > -.1) & (v[:, 0] > -.2)
    rear = lambda v, n: (v[:, 2] > 1.735) & (v[:, 0] > .2)
    # Lamps that wrap around the corner, black blades beside the window.
    lens = outline([(.395, .925), (.60, .950), (.80, .958), (.95, .950), (.95, .815), (.80, .820), (.655, .832), (.59, .872), (.41, .886)], r=.010)
    s.patch("lamp_rim", lens, FRONT, rear, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.007)
    s.take("tail_white", "tail_light", outline([(.60, .888), (.95, .888), (.95, .864), (.618, .864)], r=.004), FRONT, None, "LENS_WHITE")
    s.inlet("plate_well", outline([(-.4, .640), (.300, .640), (.330, .500), (-.4, .490)], r=.012), FRONT, behind, .016, "BODYPAINT", "BODYPAINT")
    s.patch("under", outline([(-.4, .415), (.42, .415), (.520, .385), (.700, .262), (.95, .255), (.95, .05), (-.4, .05)], r=.015), FRONT, behind, "TRIM_GLOSS")
    s.inlet("tunnel", outline([(-.4, .345), (.42, .345), (.46, .13), (-.4, .13)], r=.02), FRONT, behind, .08, "BLACK", "TRIM_GLOSS", source="under")
    s.lines([(outline([(-.4, .676), (.585, .676), (.640, .70), (.690, .86), (.680, 1.04), (.600, 1.20), (.540, 1.36)], open_end=True, r=.02), FRONT, behind)])
    # Glass-black roof.
    s.patch("roof", outline([(-.4, -.12), (.48, -.08), (.535, .02), (.535, .62), (.48, .70), (-.4, .72)], r=.05), TOP, lambda v, n: (v[:, 1] > 1.35) & (n[:, 1] > .7), "TRIM_GLOSS")
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.125), (.46, -2.100), (.74, -2.00), (.875, -1.86), (.895, -1.70)], .128, .012, -1.50))
    # Red line above the slim band that runs over the lamps, a light bar below it.
    q = on_surface(field, [(x, y, -2.6) for x, y in zip(np.linspace(.075, .84, 24), np.interp(np.linspace(.075, .84, 24), [0, .54, .81, .86], [.741, .752, .800, .812]))], (0, 0, 1), 0, 1.6)
    half.append(sweep([(-.004, -.003), (.004, -.003), (.004, .005), (-.004, .005)], q, "STRIPE", up=(0, 1, 0)))
    q = on_surface(field, [(x, .722, -2.6) for x in np.linspace(.085, .46, 9)], (0, 0, 1), 0, 1.2)
    half.append(sweep([(-.004, -.003), (.004, -.003), (.004, .004), (-.004, .004)], q, "LIGHT_WHITE", up=(0, 1, 0)))
    # Five honeycomb fog lamps a side.
    half += lamp_blocks(field, (.715, .428, -2.4), (.25, 0, -1), [(-.062, .034), (.062, .034), (0, 0), (-.062, -.036), (.062, -.036)], (.062, .026), deep=.022, r=.011)
    whole += slats((-.50, .300, -2.105), (.50, .440, -2.110), 4, .010, "TRIM_GLOSS", 5, bow=.05)
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .014), (.72, .036), (0, .040))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, LAMP_EYES, (.066, .052), deep=.026, r=.014)
    half.append(light_strip(field, LAMP, LAMP_WAY, LAMP_DAY, size=.007, deep=.010))
    half += mirror_unit((.930, 1.085, -.610), (.200, .125, .090), (.79, 1.000, -.60), shell="BODYPAINT", arm="TRIM_GLOSS", toe=8)
    half += handle(field, .13, .880, length=.17) + handle(field, .965, .900, length=.17)
    whole += wiper(field, (-.44, -.98), (.24, -.84)) + wiper(field, (.22, -1.03), (.62, -.70))
    # Roof spoiler with side blades and a wiper on the rear window.
    whole.append(wing([(x, 1.408 - .042 * (abs(x) / .57) ** 3, 1.555 - .03 * (x / .57) ** 2, .320, -4) for x in np.linspace(-.57, .57, 17)], "BODYPAINT", .09, .02))
    whole.append(block((.30, .012, .008), "TAILLIGHT", .003, 1, (0, 1.392, 1.878)))
    whole.append(block((.94, .010, .05), "TRIM_GLOSS", .003, 1, (0, 1.362, 1.80), rotation(x=8)))
    a = on_surface(field, [(0, 1.065, 2.6), (.10, 1.08, 2.6), (.30, 1.11, 2.6)], (0, 0, -1), 0, 1.4) + [0, .008, .010]
    from ..solid import tube
    whole.append(tube(a, .006, "TRIM", 6, smooth=False))
    whole.append(block((.075, .032, .020), "TRIM", .008, 2, a[0]))
    # Blades that close the gap between spoiler and window.
    from ..fittings import side_plate as plate
    half.append(plate([(1.62, 1.352), (1.800, 1.368), (1.945, 1.078), (1.88, 1.078), (1.74, 1.250)], .575, .012, "TRIM_GLOSS", .004))
    # Slim bright inserts in the bumper corners.
    q = on_surface(field, [(x, .610 - .02 * (x - .45), 2.8) for x in np.linspace(.42, .74, 8)], (0, 0, -1), 0, 1.4) + [0, 0, .004]
    half.append(sweep([(-.007, -.004), (.007, -.004), (.007, .004), (-.007, .004)], q, "TRIM_GLOSS", up=(0, 0, 1), sharp=40))
    whole.append(block((.50, .105, .006), "LABEL_WHITE", .003, 1, (0, .570, 2.108)))
    for x in (.555, ):
        half += pipe((x, .300, 2.060), .050, .18)
    a, b = tail_floor(1.66, 2.06, .160, .300, .46, (.12, .28, .42))
    half, whole = half + a, whole + b
    whole.append(tube([(0, 1.440, 1.36), (0, 1.49, 1.47)], [.013, .003], "TRIM_GLOSS", 8, smooth=False))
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
        "pillar": [(.762, 1.010, -.90), (.725, 1.100, -.74), (.682, 1.215, -.55), (.642, 1.315, -.36), (.612, 1.372, -.20)], "pedals": (.38, -.80),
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

EMBLEMS = [("BADGE_DECAL", (0, .712, -2.2), (0, .05, -1), .115, 0), ("BADGE_DECAL", (0, .915, 2.06), (0, .05, 1), .100, 0), ("SCRIPT_DECAL", (0, .795, 2.07), (0, 0, 1), .16, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.350, -.30, .90), lid=(.95, -1.72, .54), lid2=(1.00, -1.30, .50), nose=(.592, -2.19, .001), nose_way=(0, .05, -1), mouth=(.355, -2.2, .20), bumper=(.62, .635, -2.08, .18), arch=(.86, .885, -1.30, .22), behind=(.88, .70, -.84, .001), behind2=(.88, .60, -.84, .001),
    number=(.62, -.62, .29), door=(.63, -.12, .42), top=(.955, -.20, .50), low=(.335, -.20, .56), skirt=(.205, 0, .26), window=(1.165, 1.28, .001, -6), roof=(1.46, 1.05, .50), rail=(.640, 1.425, .45, .50), flank=(.62, .66, .24), flank2=(.975, .66, .36), haunch=(.80, .985, 1.60, .24), corner=(.590, 1.80, .18),
    glass=(1.245, 1.85, .62), glass_way=(0, .55, .83), deck=(1.05, 2.02, .001), tail=(.735, 2.08, .60), plate=(.570, 2.12, .40), tail_side=(.52, .535, 2.05, .18), mirror=(.93, 1.085, -.69, .13)))
SPONSORS = [q for q in SPONSORS if q[3][0][2] > .01] + [
    ("nose", "front bumper beside the badge, both sides", "4:1", [((.20, .590, -2.2), (.03, .05, -1), .26, 0)], "both"),
    ("wing-back", "front wing behind the wheel, both sides", "4:1", [((.88, .720, -.965), (1, 0, 0), .13, 0)], "both"),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.62, .93, -1.42), (.1, 1, -.15), .16, 0)], "both"),
    ("window", "rear side window, both sides", "4:1", [((.72, 1.215, 1.215), (1, .35, .05), .001, -4)], "both"),
    ("window-rear-door", "rear door window, both sides", "4:1", [((.72, 1.200, .74), (1, .35, 0), .34, 0)], "both"),
    ("door-rear", "rear door, lower field, both sides", "4:1", [((1, .400, .52), (1, 0, 0), .36, 0)], "both"),
    ("spoiler", "roof spoiler, upper side", "8:1", [((0, 1.45, 1.74), (0, 1, 0), .70, 0)]),
    ("tailgate", "tailgate below the window, both sides", "4:1", [((.46, .990, 2.1), (0, .2, .8), .20, 0)], "both"),
]
