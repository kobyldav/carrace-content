"""Tensho Sora 3.0: short two-seat coupe with a long bonnet, a double-bubble roof and a turbo straight six. Our own design in the style of its class."""
import numpy as np

from .. import roadcab, textures
from ..build import *  # noqa: F403
from ..fittings import block, handle, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Tensho Sora 3.0", "tensho-sora", "sixturbo"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 15.1
FZ, RZ = -1.235, 1.235
FR, RR = .334, .338
FT, RT = .792, .790
FW, RW = .255, .275
WHEELS = ((FZ, FR, .357, .99), (RZ, RR, .361, .99))

SCREEN = outline([(-.4, .905), (.45, .900), (.665, .885), (.700, .890), (.665, .980), (.620, 1.085), (.578, 1.175), (.548, 1.198), (.28, 1.222), (-.4, 1.214)], r=.018)
WINDOW = outline([(-.22, .865), (-.05, .970), (.12, 1.085), (.26, 1.158), (.50, 1.172), (.79, 1.146), (1.00, 1.090), (1.10, 1.020), (1.02, .938), (.83, .890), (.40, .852), (0, .840)], r=.016)
PILLARS = [outline([(.795, .8), (.835, .8), (.915, 1.25), (.875, 1.25)])]
SCREEN_BACK, SCREEN_LOW = .30, .90
REAR = outline([(-.4, .90), (.38, .92), (.455, .99), (.455, 1.26), (.405, 1.50), (-.4, 1.56)], r=.05)


def shape():
    z = [-2.35, -2.10, -1.90, -1.60, -1.235, -.80, -.35, .10, .45, .80, 1.235, 1.65, 1.95, 2.40]
    lower = lines_body(
        z, (0, .13),
        ([.60, .66, .70, .73, .74, .75, .76, .76, .76, .75, .72, .70, .66, .60], [.13, .13, .13, .13, .14, .14, .14, .14, .14, .14, .15, .16, .18, .20]),
        ([.80, .86, .895, .920, .930, .900, .875, .870, .880, .905, .935, .925, .89, .84], [.18, .18, .18, .18, .19, .19, .19, .19, .19, .19, .20, .22, .25, .27]),
        ([.80, .865, .905, .930, .938, .895, .862, .850, .862, .905, .945, .935, .90, .85], [.32, .33, .34, .36, .40, .37, .35, .35, .36, .39, .43, .44, .44, .44]),
        ([.78, .845, .890, .922, .936, .900, .872, .862, .878, .925, .950, .935, .895, .84], [.46, .47, .49, .56, .655, .60, .57, .57, .58, .62, .68, .67, .64, .62]),
        ([.70, .765, .815, .872, .905, .880, .858, .852, .862, .905, .925, .905, .86, .80], [.54, .555, .585, .675, .785, .775, .755, .76, .775, .805, .850, .845, .82, .81]),
        ([.57, .62, .67, .745, .790, .785, .775, .765, .765, .795, .825, .795, .75, .70], [.590, .615, .650, .745, .855, .855, .838, .845, .862, .885, .928, .915, .900, .900]),
        ([.38, .42, .46, .50, .54, .57, .60, .62, .62, .62, .61, .58, .56, .54], [.615, .655, .698, .772, .855, .885, .880, .885, .895, .910, .948, .945, .935, .965]),
        ([.20, .21, .23, .25, .27, .285, .30, .31, .31, .31, .305, .29, .28, .27], [.63, .672, .723, .790, .858, .895, .905, .905, .905, .915, .951, .956, .952, .993]),
        (0, [.632, .678, .733, .803, .861, .898, .910, .910, .908, .918, .953, .959, .956, .998]))
    front = nose_face([(.10, -2.00), (.17, -2.045), (.30, -2.075), (.45, -2.092), (.58, -2.096), (.66, -2.10), (.70, -2.07), (.78, -2.00), (1.0, -1.95)], .47, 2.6, .92)
    rear = tail_face([(.10, 1.98), (.25, 2.10), (.42, 2.17), (.58, 2.185), (.70, 2.150), (.82, 2.160), (.92, 2.215), (.98, 2.245), (1.1, 2.19)], .40, 2.4, .92)
    cabin = cabin_body([
        (-.66, .880, .705, .008, .780, .800), (-.42, .985, .688, .020, .778, .835), (-.14, 1.125, .638, .036, .775, .845), (.12, 1.235, .582, .045, .772, .850), (.38, 1.285, .557, .055, .770, .860),
        (.66, 1.286, .546, .062, .765, .870), (.98, 1.228, .530, .060, .750, .885), (1.30, 1.128, .505, .050, .710, .905), (1.62, 1.020, .460, .030, .63, .920), (1.88, .930, .38, .02, .50, .88)],
        front=(.25, .7, .30), rear=(.80, .7, .22), rail=.32, crown=2.5, fair=.03)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .70) / .1, 0, 1)
    top = lambda p: (p[:, 1] > .60) * 1.0
    press = outline([(-1.00, .50), (-.80, .66), (-.30, .70), (.40, .71), (.76, .74), (.66, .50), (.48, .41), (.10, .31), (-.35, .27), (-.90, .32)], r=.07)
    # Two bubbles in the roof with a valley between them.
    valley = lambda p: -.026 * np.exp(-(p[:, 0] / .130) ** 2) * np.clip((p[:, 1] - 1.02) / .12, 0, 1) * smooth_step((p[:, 2] - .02) / .25) * (1 - smooth_step((p[:, 2] - 1.05) / .5))
    # Beak above the mouth, set off by a dip below it.
    beak = lambda p: .030 * np.exp(-(p[:, 0] / .19) ** 2) * np.exp(-((p[:, 1] - .585) / .060) ** 2) * (p[:, 2] < -1.7)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.016, .016), nose_k=.040, tail_k=.030, cabin_k=.025, marks=[
        beak, hollow(outline([(-.3, .500), (.150, .500), (.190, .440), (.190, .405), (-.3, .405)], r=.02), FRONT, .022, lambda p: (p[:, 2] < 0) * 1.0, .045, low=-.3),
        hollow(press, SIDE, .026, None, .14), arch(FZ, FR, .398, .018, .055, flank), arch(RZ, RR, .402, .018, .055, flank), valley,
        # Folds: the front wing that runs into the door, the haunch, the long bonnet and the edge of the ducktail.
        crest([(-1.75, .640), (-1.45, .790), (-1.05, .845), (-.68, .800), (-.45, .710)], SIDE, .012, .14, .05, flank),
        crest([(.55, .855), (.85, .905), (1.20, .925), (1.60, .900), (2.00, .870)], SIDE, .012, .16, .06, flank),
        crest([(.30, -2.05), (.44, -1.70), (.52, -1.30), (.60, -.70)], TOP, .012, .12, .06, top)])


LAMP, LAMP_WAY = (0.6528, 0.5820, -1.8444), (0.42, 0.6, -0.68)
LAMP_LINE = [(0.461, -0.067), (0.283, -0.063), (0.066, 0.015), (-0.070, 0.055), (-0.299, 0.088), (-0.321, 0.065), (-0.306, -0.007), (-0.158, -0.049), (0.017, -0.081), (0.283, -0.090)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.35), (1.08, 1.4, 2.35), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.rear_window(REAR, where=lambda v, n: (v[:, 1] > .95) & (n[:, 1] > .2) & (v[:, 0] < .56))
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.012), .38)
    front = lambda v, n: (v[:, 2] < -1.50) & (n[:, 2] < .1)
    # A tall mouth in the middle, slanted openings outside, a slit beside the lamp and black corners.
    s.inlet("mouth", outline([(-.4, .412), (.150, .412), (.172, .395), (.188, .195), (-.4, .190)], r=.012), FRONT, front, .070, "MESH", "BODYPAINT")
    s.inlet("cheek", outline([(.318, .398), (.391, .413), (.590, .418), (.628, .395), (.656, .346), (.722, .220), (.431, .216), (.375, .290)], r=.014), FRONT, front, .070, "MESH", "TRIM_GLOSS", lip=.009, lip_material="TRIM_GLOSS")
    s.inlet("curtain", outline([(.885, .545), (.905, .545), (.862, .440), (.822, .375), (.845, .470)], r=.006), FRONT, front, .035, "BLACK", "TRIM_GLOSS")
    s.patch("lip", outline([(-.4, .160), (.56, .170), (.712, .212), (.735, .148), (.785, .150), (.863, .245), (.96, .278), (.98, .04), (-.4, .04)], r=.006), FRONT, front, "TRIM_GLOSS")
    # Bonnet that wraps over the wings, with one long joint into the door.
    s.lines([(outline([(-.4, .668), (.28, .664), (.57, .658), (1.0, .640)], open_end=True), FRONT, front)])
    s.lines([(outline([(-1.70, .640), (-1.40, .640), (-1.04, .640), (-.79, .666), (-.42, .692)], open_end=True), SIDE, right_side(.5, .1))])
    s.inlet("slot", outline([(.822, -1.04), (.838, -1.03), (.862, -.87), (.890, -.74), (.899, -.62), (.884, -.625), (.868, -.75), (.846, -.86)], r=.004), TOP, lambda v, n: (v[:, 1] > .66) & (n[:, 1] > .15), .022, "BLACK", "TRIM_GLOSS")
    s.patch("marker", outline([(-1.530, .598), (-1.512, .598), (-1.612, .448), (-1.634, .448)], r=.004), SIDE, right_side(.6, 0), "LIGHT_AMBER")
    s.patch("a_post", outline([(-.60, .860), (.10, 1.205), (.215, 1.150), (-.05, .990), (-.235, .855)], r=.01), SIDE, lambda v, n: (v[:, 0] > .45) & (v[:, 1] > .868), "TRIM_GLOSS")
    door = outline([(-.35, .215), (-.36, .43), (-.40, .66), (-.47, .80), (-.60, 1.60), (.86, 1.60), (.815, .90), (.785, .74), (.70, .545), (.585, .415), (.44, .235)], r=.035)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .4) & (n[:, 0] > .1) & (v[:, 1] < 1.180))
    # Tall slit behind the door.
    s.inlet("door_slot", outline([(.768, .735), (.782, .735), (.776, .640), (.700, .520), (.590, .405), (.580, .413), (.680, .532), (.750, .645)], r=.004), SIDE, right_side(.5, 0), .022, "BLACK", "TRIM_GLOSS")
    s.patch("sill", outline([(-.92, .05), (-.92, .165), (.60, .200), (.78, .300), (.90, .315), (.90, .05)], r=.01), SIDE, lambda v, n: v[:, 0] > .2, "TRIM_GLOSS")
    side = right_side(.5, .1)
    s.gap("paint", lambda a, b: np.hypot(a - 1.17, b - .800) - .070, SIDE, .003, where=side)
    behind = lambda v, n: (v[:, 2] > 1.60) & (n[:, 2] > -.1)
    rear = lambda v, n: (v[:, 2] > 1.50) & (v[:, 0] > .2)
    # Lamps that start as a point in the middle and grow around the corner.
    lens = outline([(.360, .762), (.52, .805), (.68, .848), (.80, .862), (.95, .850), (.95, .765), (.82, .742), (.62, .738)], r=.010)
    s.patch("lamp_rim", lens, FRONT, rear, "TRIM_GLOSS")
    s.take("tail_light", "lamp_rim", lens, FRONT, None, "TAILLIGHT", grow=-.008)
    s.inlet("tail_vent", outline([(.865, .690), (.880, .690), (.862, .520), (.846, .520)], r=.005), FRONT, rear, .030, "BLACK", "TRIM_GLOSS")
    s.patch("under", outline([(-.4, .470), (.44, .465), (.520, .420), (.655, .265), (.76, .270), (.84, .375), (.98, .380), (.98, .05), (-.4, .05)], r=.012), FRONT, behind, "TRIM_GLOSS")
    s.inlet("tunnel", outline([(-.4, .345), (.40, .345), (.46, .13), (-.4, .13)], r=.02), FRONT, behind, .10, "BLACK", "TRIM_GLOSS", source="under")
    s.inlet("plate_well", outline([(-.4, .655), (.275, .655), (.300, .520), (-.4, .520)], r=.012), FRONT, behind, .018, "BODYPAINT", "BODYPAINT")
    boot = outline([(-.4, .80), (.46, .80), (.535, .90), (.56, 1.45), (.60, 1.92), (.56, 2.6), (-.4, 2.6)], r=.05)
    s.lines([(boot, TOP, from_above(.86, .3)), (outline([(-.4, .705), (.40, .715), (.52, .745)], open_end=True), FRONT, behind)], ["paint"])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.070), (.40, -2.035), (.66, -1.945), (.80, -1.82), (.88, -1.68)], .118, .012, -1.45))
    from ..fittings import floor_plate
    half.append(floor_plate([(.895, -.86), (.885, 0), (.905, .84), (.70, .84), (.70, -.86)], .135, .014, "TRIM_GLOSS", .004))
    # Cross bar and frame inside the outer openings.
    half += [q for q in slats((.40, .300, -1.985), (.64, .372, -1.955), 2, .014, "TRIM_GLOSS", 8, bow=.05)]
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.92, .016), (.72, .040), (0, .045))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(-.010, -.022), (-.095, -.006), (-.175, .010)], (.044, .036), deep=.026, r=.010, turn=-10)
    half.append(light_strip(field, LAMP, LAMP_WAY, [(.370, -.074), (.168, -.080), (-.012, -.063), (-.135, -.048), (-.180, -.030), (-.233, .020), (-.272, .056)], size=.006, deep=.008))
    half += mirror_unit((.925, .958, -.080), (.205, .118, .085), (.790, .868, -.12), shell="TRIM_GLOSS", arm="TRIM_GLOSS", toe=9)
    # Oval bowl with the pull across it.
    half += handle(field, .665, .742, length=.15)
    whole += wiper(field, (-.38, -.66), (.20, -.49)) + wiper(field, (.18, -.72), (.58, -.28))
    half += pipe((.565, .255, 2.055), .052, .18)
    a, b = tail_floor(1.55, 2.05, .150, .275, .40, (.10, .24))
    half, whole = half + a, whole + b
    # Fog lamp like in single-seaters, in the diffuser, and reflectors beside it.
    whole.append(block((.11, .065, .03), "TAILLIGHT", .012, 2, (0, .405, 2.160)))
    q = on_surface(field, [(x, .425, 2.7) for x in np.linspace(.32, .47, 5)], (0, 0, -1), 0, 1.4)
    half.append(sweep([(-.012, -.006), (.012, -.006), (.012, .004), (-.012, .004)], q, "TAILLIGHT", up=(0, 0, 1), sharp=40))
    whole.append(block((.46, .100, .006), "LABEL_WHITE", .003, 1, (0, .588, 2.180)))
    from ..solid import tube
    whole.append(tube([(0, 1.258, .77), (0, 1.305, .87)], [.012, .003], "BODYPAINT", 8, smooth=False))
    return half, whole


def wheels():
    return wheel_set((FR, FW, .243, FZ, FT, .180), (RR, RW, .243, RZ, RT, .175), "race5twin", lock=False, bolts_n=5, dishes=(.026, .046))


EYE = (-.355, 1.105, .455)
WHEEL_AT, WHEEL_TILT = (-.355, .868, -.005), 23


def cockpit(field):
    z, y = .112, -.058
    dash = [(-.84, .905), (-.52, .955), (-.37, .958), (-.330, .935), (-.330, .885), (-.350, .860), (-.352, .80), (-.40, .78), (-.42, .71), (-.48, .67), (-.84, .65)]
    return roadcab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-.68, 1.36), "floor": .20, "floor_x": .74, "belt": .955, "tunnel": (.125, .45), "back": 1.12, "face": -.34 + z,
        "pillar": [(.748, .930, -.42), (.714, 1.000, -.28), (.674, 1.080, -.10), (.630, 1.155, .07), (.590, 1.205, .22)], "pedals": (.34, -.52),
        "dash": [(a + z, b + y) for a, b in dash], "dash_width": .76,
        "cluster": (.930 + y, -.345 + z, .300, .112), "dials": [(0, 0, .053, "GAUGE_FACE", "rpm", 8000, 240)], "lcd": (.098, 0, .080, .060), "panes": [(-.098, 0, .080, .060, "SCREEN_CAR")], "ring": "TRIM_GLOSS", "cowl_power": 3.4,
        "screen": (.0, .992 + y, -.346 + z, .215, .095, -5, 8), "vents": [(-.066, .868 + y, -.334 + z, .112, .030), (.066, .868 + y, -.334 + z, .112, .030), (-.66, .895 + y, -.318 + z, .090, .034), (.66, .895 + y, -.318 + z, .090, .034)], "vent_ring": "SATIN_TRIM",
        "keys": (0, .820 + y, -.350 + z, 8, .024, 12), "knobs": [(-.075, .755 + y, -.398 + z, .015, 25), (.075, .755 + y, -.398 + z, .015, 25)],
        "strip": [(.846 + y, .020, "SATIN_TRIM"), (.826 + y, .005, "STRIPE")], "strip_x": (.14, .60), "strip_z": -.336 + z,
        "console": [(-.30, .640), (-.18, .590), (.02, .565), (.30, .560), (.52, .560)], "shifter": (.00, "lever"), "controls": [(-.110, -.05, "button"), (-.110, 0, "button"), (-.110, .05, "red"), (.10, .05, "knob")], "cups": .24, "armrest": (.42, .20), "console_trim": "CARBON_FIBER",
        "hip": (-.355, .395, .450), "racing_seats": True, "seat_back": "LEATHER", "cloth": "SEAT_ACCENT", "cloth_edge": "LEATHER", "door": (-.38, .50), "pillar_z": .60, "visor": (1.212, .190, 10), "mirror": ((0, 1.155, .075), (.22, .058), (6, -14), (0, .05, -.02)),
        "wheel": "flat", "wheel_radius": .180, "grip": "LEATHER", "wheel_keys": [(-.050, -.050, "SWITCH_RED")], "belts": "BELT"})


PICTURES = {"tread": "semi", "tyre": ("VARGO", "255/35 R19  275/35 R19"), "gauge": textures.dial(8000, 1000, 250, 7000, "x1000 r/min", digits=1000, name="SORA"), "badge": textures.badge("TENSHO", "T", (20, 20, 22), (222, 222, 224), shape="round"), "script": textures.script("SORA", (30, 31, 34), (256, 64))}
LOOK = {"BODYPAINT": ((.72, .36, .010), .12, .18), "BODYPAINT_SECOND": ((.010, .010, .011), 0, .2), "RIM": ((.030, .030, .032), .8, .28), "STRIPE": ((.72, .36, .01), 0, .5), "CALIPER": ((.55, .012, .012), .2, .3), "BELT": ((.03, .03, .032), 0, .75), "STITCH": ((.72, .36, .01), 0, .8), "SATIN_TRIM": ((.22, .22, .23), .85, .3), "SEAT_ACCENT": ((.055, .055, .058), 0, .95)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.10, rear_wheel_inertia=1.20, mass=1570, front_share=.505, cg_height=.460,
    body_inertia=[2020, 2150, 540], collision_size=[1.82, .62, 4.25], spring=[56000, 56000, 60000, 60000], damper=[4900, 4900, 5000, 5000], arb=[30000, 24000], static_camber=[-1.8, -1.8], camber_gain=[-16, -15], roll_center=[.05, .10], torsional_stiffness=39000, unsprung_mass=[38, 40],
    gears=[4.60, 2.85, 1.77, 1.28, 1.00, .79], final_drive=3.15, efficiency=.90, upshift_time=.10, downshift_time=.11, engine_inertia=.16, idle_rpm=750, redline_rpm=7000, rpm_points=[750, 1600, 2500, 3500, 4500, 5200, 6000, 6600, 7000, 7200], torque_points=[190, 330, 385, 400, 400, 395, 350, 310, 280, 220],
    turbos=[{"max_boost": .25, "wastegate": .25, "reference_rpm": 2400, "gamma": 2.2, "lag_up": .988, "lag_down": .980}], clutch_capacity=900, engine_pumping_nm=38, drive="RWD", diff_power=.52, diff_coast=.22, diff_preload=40,
    brake_total=13800, brake_front=.60, asphalt_mu=1.23, curb_mu=1.02, load_sensitivity=.09, reference_load=3900, front_lat_grip=1.03, rear_lat_grip=1.045, rear_long_grip=1.05, axle_peak_slip=[.125, .130], axle_slide=[.94, .955], peak_slip_ratio=.122, front_relaxation=.25, rear_relaxation=.27,
    steering_lock_deg=37, aero_body_area=.66, aero_front_area=.16, aero_rear_area=.26, aero_side_area=1.7)

EMBLEMS = [("BADGE_DECAL", (0, .600, -2.10), (0, .35, -.95), .085, 0), ("BADGE_DECAL", (0, .875, 2.18), (0, 0, 1), .075, 0), ("SCRIPT_DECAL", (0, .765, 2.17), (0, 0, 1), .14, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.180, .06, .84), lid=(.82, -1.50, .54), lid2=(.90, -1.02, .50), nose=(.535, -2.18, .38), nose_way=(0, .2, -1), mouth=(.300, -2.18, .22), bumper=(.62, .475, -1.98, .20), arch=(.89, .85, -1.22, .22), behind=(.90, .590, -.69, .19), behind2=(.90, .490, -.69, .19),
    number=(.60, -.19, .28), door=(.62, .24, .40), top=(.800, .00, .44), low=(.295, .0, .54), skirt=(.196, 0, .26), window=(1.075, .59, .15, -8), roof=(1.27, .44, .001), rail=(.600, 1.245, .30, .40), flank=(.810, .60, .17), flank2=(.790, .45, .12), haunch=(.90, .92, 1.44, .28), corner=(.455, 1.72, .20),
    glass=(1.21, 1.10, .56), deck=(1.0, 1.72, .60), tail=(.915, 2.21, .001), plate=(.588, 2.19, .40), tail_side=(.60, .50, 2.1, .16), mirror=(.925, .965, -.17, .12)))
SPONSORS = [q for q in SPONSORS if q[0] not in ("roof", "tail")] + [
    ("roof", "roof, on each bubble", "4:1", [((.29, 1.3, .40), (0, 1, 0), .34, 0)], "both"),
    ("tail", "tail below the lamps", "8:1", [((0, .725, 2.2), (0, 0, 1), .001, 0)]),
    ("lid-side", "bonnet, outer edge, both sides", "4:1", [((.50, .90, -1.30), (.1, 1, -.15), .20, 0)], "both"),
    ("door-rear", "door, second row, both sides", "4:1", [((1, .420, .10), (1, 0, 0), .36, 0)], "both"),
    ("lip", "front bumper, below the outer openings, both sides", "8:1", [((.52, .193, -2.1), (.2, 0, -1), .22, 0)], "both"),
]
SPONSORS = [q for q in SPONSORS if q[0] != "tail"]
