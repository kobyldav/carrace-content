"""Vantero V10 GT3: a wedge full of hexagons with a high-revving V10. Our own design in the style of its class."""
import numpy as np

from .. import racecab, textures
from ..build import *  # noqa: F403
from ..fittings import block, floor_plate, mirror_unit, pipe, side_plate, slats, wiper

NAME, KEY, SOUND = "Vantero V10 GT3", "vantero-v10-gt3", "v10race"
# Degrees of the steering wheel for one degree of the front wheels.
RATIO = 12
FZ, RZ = -1.320, 1.325
FR, RR = .345, .355
FT, RT = .850, .835
FW, RW = .305, .330
WHEELS = ((FZ, FR, .366, 1.02), (RZ, RR, .384, 1.03))

SCREEN = outline([(-.4, .775), (.30, .780), (.62, .795), (.800, .820), (.765, .890), (.700, 1.000), (.650, 1.078), (.610, 1.105), (.40, 1.135), (-.4, 1.150)], r=.018)
WINDOW = outline([(-1.150, .808), (-.90, .930), (-.62, 1.045), (-.36, 1.108), (-.10, 1.125), (.18, 1.100), (.45, 1.030), (.68, .950), (.40, .905), (-.10, .866), (-.45, .826), (-.80, .800)], r=.012)
PILLARS = [outline([(.210, .7), (.245, .7), (.130, 1.3), (.095, 1.3)]), outline([(-.80, .7), (-.775, .7), (-.835, 1.3), (-.86, 1.3)])]
SCREEN_BACK, SCREEN_LOW = -.1, .72
REAR = None


def shape():
    z = [-2.55, -2.35, -2.12, -1.75, -1.32, -.95, -.50, 0, .50, .90, 1.325, 1.78, 2.12, 2.42]
    lower = lines_body(
        z, (0, .10),
        ([.60, .68, .74, .78, .80, .80, .84, .86, .86, .84, .80, .78, .74, .68], [.10, .10, .10, .10, .10, .10, .10, .10, .10, .10, .12, .17, .23, .29]),
        ([.86, .90, .935, .960, .968, .930, .925, .935, .950, .97, .985, .975, .94, .88], [.16, .16, .16, .16, .16, .16, .15, .15, .16, .18, .22, .28, .34, .40]),
        ([.85, .895, .935, .965, .975, .920, .885, .885, .905, .950, .988, .978, .94, .87], [.26, .28, .31, .34, .37, .38, .37, .36, .37, .40, .44, .47, .49, .51]),
        ([.83, .885, .925, .955, .974, .920, .872, .872, .905, .950, .985, .970, .93, .86], [.325, .365, .420, .535, .680, .600, .57, .58, .60, .63, .66, .67, .66, .64]),
        ([.72, .775, .830, .890, .932, .885, .855, .858, .885, .915, .935, .915, .865, .80], [.375, .425, .510, .660, .790, .730, .700, .725, .765, .810, .845, .825, .78, .73]),
        ([.56, .61, .665, .730, .775, .785, .790, .795, .805, .820, .825, .800, .745, .68], [.398, .452, .550, .705, .832, .812, .775, .800, .865, .925, .955, .915, .85, .78]),
        ([.40, .43, .460, .495, .535, .575, .60, .62, .64, .65, .65, .62, .58, .53], [.408, .465, .565, .706, .802, .815, .80, .830, .895, .955, .975, .945, .885, .815]),
        ([.20, .21, .225, .24, .26, .28, .30, .31, .32, .32, .32, .31, .29, .26], [.412, .470, .570, .705, .792, .812, .80, .835, .90, .950, .965, .935, .885, .82]),
        (0, [.414, .472, .572, .704, .788, .81, .805, .84, .90, .947, .960, .932, .885, .822]))
    front = nose_face([(.05, -2.20), (.14, -2.30), (.24, -2.335), (.33, -2.335), (.40, -2.30), (.47, -2.22), (.60, -2.08), (.85, -1.92)], .44, 2.3, .95)
    rear = tail_face([(.10, 1.80), (.25, 1.88), (.42, 1.94), (.58, 1.98), (.70, 2.01), (.80, 2.045), (.88, 2.05), (1.0, 1.95)], .20, 2.4, .95)
    cabin = cabin_body([
        (-1.62, .61, .80, .006, .84, .58), (-1.40, .765, .785, .008, .84, .70), (-1.00, .945, .735, .020, .835, .775), (-.60, 1.110, .665, .036, .820, .815), (-.25, 1.190, .620, .055, .810, .845),
        (.05, 1.203, .590, .065, .800, .870), (.45, 1.168, .560, .068, .785, .895), (.90, 1.092, .535, .058, .750, .915), (1.35, 1.012, .495, .040, .700, .90), (1.68, .925, .44, .022, .58, .80), (1.90, .84, .35, .012, .42, .65)],
        front=(-.2, .7, .26), rear=(.60, .8, .20), rail=.45, fair=.03)
    # Straight folds everywhere: a wedge pressed into the door, a line up to the end of the glass, hard edges beside the bonnet and round the tail.
    press = outline([(-1.00, .22), (-.96, .50), (-.40, .55), (.20, .52), (.42, .40), (.42, .24)], r=.05)
    flank = lambda p: np.clip((np.abs(p[:, 0]) - .72) / .1, 0, 1)
    back = lambda p: np.clip((p[:, 2] - 1.75) / .15, 0, 1)
    return whole_body(lower, [], front, rear, cabin, WHEELS, lips=(.008, .008), nose_k=.035, tail_k=.02, cabin_k=.02, marks=[
        hollow(press, SIDE, .024, None, .22), arch(FZ, FR, .40, .014, .06, flank), arch(RZ, RR, .41, .014, .06, flank),
        crest([(-.95, .585), (-.40, .655), (.30, .725), (.95, .835), (1.45, .885)], SIDE, .014, .16, .07, flank),
        crest([(.30, -2.22), (.42, -1.90), (.53, -1.58), (.70, -1.22)], TOP, .010, .06, .10, lambda p: (p[:, 1] > .40) * 1.0),
        crest([(.62, -2.10), (.72, -1.80), (.82, -1.40), (.84, -1.05)], TOP, .008, .10, .07, lambda p: (p[:, 1] > .45) * 1.0),
        crest([(-1.2, .775), (.40, .775), (.70, .762), (.88, .700)], FRONT, .024, .035, .035, back),
        hollow(outline([(-1.0, .738), (.60, .738), (.82, .712), (.86, .600), (.74, .360), (-1.0, .350)], r=.02), FRONT, .045, lambda p: np.clip((p[:, 2] - 1.78) / .1, 0, 1), .04, -1)])


LAMP, LAMP_WAY = (.585, .555, -1.945), (.32, .66, -.68)
LAMP_LINE = [(.250, -.040), (.175, -.108), (.050, -.086), (-.040, -.040), (-.100, .060), (-.150, .178), (-.072, .150), (.063, .078)]


def bodywork(cell=.006):
    s = Cuts(shape(), (0, .02, -2.6), (1.16, 1.3, 2.5), cell)
    s.houses(WHEELS)
    s.windscreen(SCREEN, SCREEN_LOW, SCREEN_BACK)
    s.side_window(WINDOW, PILLARS)
    s.lamp(LAMP, LAMP_WAY, outline(LAMP_LINE, r=.006), .36)
    front = lambda v, n: (v[:, 2] < -1.75) & (n[:, 2] < .1)
    # A dark mask with one wide mouth between two upright fins, a net on either side.
    s.patch("band", outline([(-.4, .368), (.30, .366), (.68, .345), (.615, .16), (.62, .04), (-.4, .04)], r=.008), FRONT, front, "TRIM_GLOSS")
    s.patch("chin", outline([(.60, .135), (.99, .135), (.99, .04), (.60, .04)], r=.004), FRONT, front, "CARBON_FIBER")
    s.inlet("mouth_mid", outline([(-.3, .345), (.300, .343), (.365, .322), (.345, .165), (-.3, .165)], r=.010), FRONT, front, .10, "MESH", "TRIM_GLOSS", source="band")
    s.inlet("mouth", outline([(.455, .325), (.625, .322), (.590, .190), (.560, .165), (.455, .165)], r=.012), FRONT, front, .05, source="band")
    up = from_above(.4, .25)
    lid = outline([(-.4, -2.155), (.38, -2.140), (.44, -2.05), (.50, -1.70), (.62, -1.25), (.60, -1.12), (-.4, -1.16)], r=.02)
    s.lines([(lid, TOP, up)])
    s.inlet("lid_vent", outline([(.075, -1.835), (.345, -1.815), (.440, -1.545), (.445, -1.430), (.075, -1.475)], r=.012), TOP, up, .075, "BLACK", "CARBON_FIBER", lip=.012, lip_material="CARBON_FIBER")
    s.inlet("fin_vent", outline([(.392, -1.960), (.485, -1.835), (.395, -1.845)], r=.006), TOP, up, .035, "BLACK", "CARBON_FIBER")
    s.inlet("pad", lambda a, b: np.hypot((a - .330) / .55, (b + 2.045) - .25 * (a - .33)) - .055, TOP, up, .010, "TRIM", "TRIM_GLOSS")
    for k in range(7):
        z = -1.41 + .056 * k
        s.inlet("gill%d" % k, outline([(.715, z), (.835, z + .022), (.838, z + .044), (.712, z + .024)], r=.003), TOP, lambda v, n: (v[:, 1] > .6) & (n[:, 1] > .3), .03, "BLACK", "TRIM_GLOSS")
    door = outline([(-.72, .24), (-.80, .50), (-.86, .70), (-.80, .84), (-.45, 1.3), (.16, 1.3), (.30, .90), (.44, .72), (.38, .45), (.22, .24)], r=.05)
    s.gap(["paint", "side"], door, SIDE, .0045, where=lambda v, n: (v[:, 0] > .35) & (n[:, 0] > .1) & (v[:, 1] < 1.085))
    s.inlet("scoop", outline([(.455, .575), (.490, .632), (.630, .640), (.655, .600), (.600, .440), (.530, .270), (.385, .260), (.355, .300), (.440, .430)], r=.012), SIDE, right_side(.6, -.6), .12, "MESH", "CARBON_FIBER", lip=.016, lip_material="CARBON_FIBER")
    s.patch("sill", outline([(-1.0, .04), (-1.0, .195), (-.10, .270), (.12, .345), (.24, .400), (.40, .345), (1.05, .260), (1.05, .04)], r=.01), SIDE, lambda v, n: v[:, 0] > .2, "CARBON_FIBER")
    # The black frame of the side glass runs on over the shoulder and forward along the fold in the door.
    s.patch("blade", outline([(-.55, .640), (.10, .708), (.45, .752), (.78, .845), (.62, .955), (.70, .965), (.92, .880), (.93, .845), (.74, .790), (.40, .722), (-.40, .640)], r=.006), SIDE, right_side(.6, .02), "BODYPAINT_SECOND")
    s.inlet("wake", outline([(-.955, .24), (-.890, .24), (-.850, .50), (-.900, .64), (-.955, .58)], r=.008), SIDE, right_side(.6, -.5), .10, "BLACK", "CARBON_FIBER")
    side = right_side(.55, .1)
    s.lines([(outline([(-1.66, .60), (-1.78, .46), (-1.88, .36), (-1.94, .05)], open_end=True), SIDE, lambda v, n: (v[:, 0] > .5) & (n[:, 0] > .1)), (outline([(1.72, .74), (1.84, .52), (1.92, .05)], open_end=True), SIDE, side)])
    behind = lambda v, n: (v[:, 2] > 1.80) & (n[:, 2] > -.1)
    s.inlet("tail", outline([(-.4, .672), (.52, .672), (.84, .690), (.86, .615), (.70, .540), (.60, .42), (-.4, .40)], r=.010), FRONT, behind, .05, "MESH", "TRIM_GLOSS", lip=.014, lip_material="TRIM_GLOSS")
    s.patch("under", outline([(-.4, .330), (.60, .330), (.92, .400), (1.0, .05), (-.4, .05)], r=.008), FRONT, behind, "CARBON_FIBER")
    # Engine cover: louvres down the back.
    cover = outline([(-.4, .62), (.42, .60), (.50, .66), (.50, 1.60), (.44, 1.98), (-.4, 2.02)], r=.015)
    s.patch("cover", cover, TOP, from_above(.6, .3), "BODYPAINT_SECOND")
    for k in range(6):
        z = .74 + .185 * k
        w = .40 - .012 * k
        s.inlet("slat%d" % k, outline([(-.3, z), (w * .55, z), (w, z - .045), (w, z + .055), (w * .55, z + .100), (-.3, z + .100)], r=.008), TOP, from_above(.6, .3), .045, "BLACK", "TRIM_GLOSS", source="cover")
    s.lines([(outline([(.56, .80), (.60, 1.40), (.62, 2.10)], open_end=True), TOP, from_above(.6, .5))])
    return s


def fittings(field):
    half, whole = [], []
    whole.append(splitter([(0, -2.46), (.45, -2.43), (.78, -2.29), (.945, -2.02), (.965, -1.78)], .098, .014, -1.58))
    half.append(side_plate([(-2.06, .098), (-1.80, .098), (-1.77, .24), (-1.88, .24), (-2.04, .16)], .970, .006, "CARBON_FIBER", .002))
    half += [canard(field, [(-2.10, .195, .02), (-1.96, .195, .055), (-1.82, .240, .06), (-1.73, .315, .03)])]
    whole += slats((-.30, .200, -2.23), (.30, .310, -2.235), 4, .016, "TRIM", 8)
    half += [side_plate([(-2.36, .11), (-2.10, .11), (-2.10, .345), (-2.27, .345), (-2.33, .25)], .405, .030, "TRIM_GLOSS", .008)]
    half.append(floor_plate([(1.005, -.86), (1.012, .70), (.985, .90), (.70, .90), (.70, -.86)], .112, .012, "CARBON_FIBER", .004))
    half.append(side_plate([(.50, .11), (.88, .11), (.88, .33), (.80, .33)], 1.000, .007, "CARBON_FIBER", .002))
    half.append(lamp_inside(field, LAMP, LAMP_WAY, LAMP_LINE, ((1.0, .003), (.93, .016), (.72, .034), (0, .040))))
    half += lamp_blocks(field, LAMP, LAMP_WAY, [(.075, -.010), (-.025, .050)], (.032, .028), deep=.028, r=.012, turn=30)
    half += [light_strip(field, LAMP, LAMP_WAY, q, size=.005, deep=.010) for q in ([(.215, -.050), (.165, -.092), (.105, -.085), (.130, -.030), (.155, .010)], [(.105, -.085), (.045, -.072), (.030, -.020), (.045, .062)], [(.045, -.072), (-.035, -.028), (-.090, .060), (-.130, .150)])]
    half += mirror_unit((.990, .860, -.750), (.200, .100, .080), (.80, .775, -.80), shell="BODYPAINT_SECOND", arm="CARBON_FIBER", toe=10, sweep_back=.55)
    whole += wiper(field, (.0, -1.06), (.05, -.44))
    half += pins(field, [(.40, -2.06), (.56, -1.20), (.44, .72), (.42, 1.90)])
    whole.append(tow_hook((-.52, .245, -2.25)))
    # Roof snorkel with a sharp back.
    from ..field import mesh, prism
    from ..part import part
    prof = prism(outline([(.04, 1.12), (.035, 1.290), (.24, 1.292), (.98, 1.120), (.98, 1.02), (.04, 1.06)], r=.012), SIDE, -.17, .17, .02)
    v, f = mesh(prof, (-.19, 1.0, .01), (.19, 1.31, 1.01), .009)
    whole.append(part(v, f, "CARBON_FIBER"))
    whole.append(block((.28, .058, .008), "BLACK", .012, 2, (0, 1.246, .034)))
    from ..solid import tube
    whole.append(tube([(-.26, 1.130, .30), (-.26, 1.36, .35)], [.004, .0015], "TRIM", 6, smooth=False))
    # Tail lamps: three bent strokes.
    for x0, x1, x2, y in ((.60, .655, .71, .615), (.69, .745, .80, .625)):
        q = on_surface(field, [(x0, y + .025, 2.6), (x1, y + .025, 2.6), (x2, y - .020, 2.6)], (0, 0, -1), 0, 1.4) - [0, 0, .010]
        half.append(sweep([(-.007, -.010), (.007, -.010), (.007, .010), (-.007, .010)], q, "TAILLIGHT", up=(0, 0, 1)))
    for x in (.17, .29):
        half += pipe((x, .530, 2.03), .050, .16, squash=1.15)
    half.append(block((.29, .13, .05), "CARBON_FIBER", .02, 2, (.23, .530, 1.94)))
    a, b = tail_floor(1.58, 2.10, .115, .325, .82, (.12, .28, .44, .62, .81))
    half, whole = half + a, whole + b
    whole += two_part_wing(.985, 1.125, 1.735, .245, .075, 6, 24)
    half.append(side_plate([(1.690, 1.200), (1.710, 1.050), (1.98, 1.045), (2.055, 1.09), (2.075, 1.215)], .990, .010, "BODYPAINT", .003))
    # Gooseneck: two struts a side that hold the wing from above.
    neck = smooth_path([(1.665, .90, 0), (1.700, 1.05, 0), (1.745, 1.19, 0), (1.800, 1.250, 0), (1.875, 1.240, 0), (1.945, 1.170, 0)], 5)[:, :2]
    wide = np.interp(np.linspace(0, 1, len(neck)), [0, .5, .8, 1], [.022, .018, .030, .012])
    way = np.gradient(neck, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    off = np.column_stack([-way[:, 1], way[:, 0]]) * wide[:, None]
    half += [side_plate(np.vstack([neck + off, (neck - off)[::-1]]), x, .010, "CARBON_FIBER", .002) for x in (.385, .425)]
    return half, whole


def wheels():
    return wheel_set((FR, FW, .248, FZ, FT, .192), (RR, RW, .248, RZ, RT, .182), "race10", dishes=(.035, .070))


EYE = (-.345, .965, .130)
WHEEL_AT, WHEEL_TILT = (-.345, .775, -.345), 21


def cockpit(field):
    return racecab.build(__import__(__name__, fromlist=["x"]), field, {
        "room": (-1.10, .95), "floor": .16, "floor_x": .75, "belt": .840, "tunnel": (.12, .37), "hip": (-.345, .280, .145), "back": .64, "recline": 29,
        "dash": [(-1.10, .745), (-.76, .805), (-.63, .800), (-.585, .770), (-.605, .70), (-.65, .650), (-.73, .59), (-1.10, .57)], "dash_width": .78, "pod": (.840, -.560, .165, .080),
        "panel": (.05, .655, -.525, .200, .230, -12, 22), "hoop": .50, "roof": 1.070, "rail": .515, "pillar": [(.785, .815, -1.17), (.740, .905, -.98), (.690, .990, -.80), (.630, 1.075, -.58), (.585, 1.115, -.40)],
        "pedals": (.29, -.95), "mirror": ((0, 1.028, -.245), (.22, .055), (6, -14)), "switches": ["SWITCH_GREEN", "SWITCH_YELLOW", "SWITCH_RED", "LABEL_WHITE", "SWITCH", "SWITCH_BLUE"], "door": "BODYPAINT_SECOND"})


PICTURES = {"tread": "slick", "tyre": ("VARGO", "325/705-18  SLICK", (150, 220, 40)), "drilled": False, "grille": "hex", "badge": textures.badge("VANTERO", "V", (16, 16, 18), (205, 170, 60)), "script": textures.script("VANTERO", (18, 18, 20))}
LOOK = {"BODYPAINT": ((.10, .46, .020), .15, .18), "BODYPAINT_SECOND": ((.010, .010, .011), 0, .25), "RIM": ((.025, .025, .027), .7, .32), "LOCK": ((.12, .45, .03), .7, .3), "CAGE": ((.10, .11, .11), .2, .5), "CAGE_WHITE": ((.045, .045, .048), 0, .7), "STRIPE": ((.12, .45, .03), 0, .6), "CALIPER": ((.60, .48, .02), .1, .3), "BELT": ((.10, .36, .03), 0, .75), "STITCH": ((.12, .45, .03), 0, .8)}

PHYSICS = base_physics(
    front_radius=FR, rear_radius=RR, front_z=FZ, rear_z=RZ, front_half_track=FT, rear_half_track=RT, front_width=FW, rear_width=RW, front_wheel_inertia=1.3, rear_wheel_inertia=1.5, mass=1330, front_share=.42, cg_height=.420,
    body_inertia=[1660, 1790, 490], collision_size=[1.95, .55, 4.6], spring=[152000, 152000, 134000, 134000], damper=[8800, 8800, 8200, 8200], arb=[70000, 24000], static_camber=[-3.2, -2.3], camber_gain=[-17, -14], roll_center=[.035, .06], torsional_stiffness=36000, unsprung_mass=[32, 36],
    gears=[2.93, 2.19, 1.73, 1.42, 1.19, 1.02], final_drive=4.05, efficiency=.93, upshift_time=.05, downshift_time=.055, engine_inertia=.10, idle_rpm=1200, redline_rpm=8600, rpm_points=[1100, 2500, 3500, 4500, 5500, 6500, 7500, 8200, 8600, 9000], torque_points=[250, 370, 430, 485, 530, 548, 520, 478, 440, 360],
    clutch_capacity=860, engine_pumping_nm=62, drive="RWD", diff_power=.46, diff_coast=.40, diff_preload=110,
    brake_total=14300, brake_front=.60, asphalt_mu=1.55, curb_mu=1.08, load_sensitivity=.12, reference_load=3400, front_lat_grip=1.00, rear_lat_grip=1.075, rear_long_grip=1.12, axle_peak_slip=[.102, .098], axle_slide=[.89, .90], peak_slip_ratio=.104, front_relaxation=.23, rear_relaxation=.23,
    steering_lock_deg=30, aero_body_area=1.08, aero_front_area=1.38, aero_rear_area=2.10, aero_side_area=1.6)

EMBLEMS = [("BADGE_DECAL", (0, .455, -2.28), (0, .75, -.65), .062, 0), ("SCRIPT_DECAL", (0, .795, 2.24), (0, .6, .8), .30, 0)]
SPONSORS = usual_places(dict(
    fz=FZ, rz=RZ, screen=(1.065, -.40, .90), lid=(.55, -1.98, .40), lid2=(.72, -1.64, .13), nose=(.412, -2.28, .44), nose_way=(0, .5, -.85), mouth=(.145, -2.36, .24), bumper=(.76, .275, -2.14, .17), arch=(.84, .72, -1.60, .14), behind=(.95, .715, -.88, .17), behind2=(.95, .665, -.70, .15),
    number=(.515, -.545, .25), door=(.38, -.10, .54), top=(.815, -.30, .56), low=(.255, -.14, .52), skirt=(.155, 0, .46), window=(1.010, .34, .15, -14), roof=(1.19, -.12, .32), rail=(.580, 1.105, .02, .40), flank=(.70, .82, .13), flank2=(.80, .92, .17), haunch=(.95, .86, 1.33, .44), corner=(.60, 1.72, .14),
    deck=(.89, 1.93, .52), tail=(.702, 2.05, .34), plate=(.366, 2.00, .17), wing=(1.15, 1.85, .56), flap=(1.21, 1.995, .56), endplate=(.99, 1.125, 1.88, .30), mirror=(.99, .860, -.82, .12)))
SPONSORS += [("scoop", "sides of the roof scoop, both sides", "4:1", [((.17, 1.240, .26), (1, 0, 0), .17, -6)], "both"), ("cover-side", "beside the engine cover, both sides", "8:1", [((.67, .91, 1.35), (.2, 1, 0), .30, 90)], "both")]
