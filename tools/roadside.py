"""What stands and lies beside the road as at a grand prix: distance boards (on posts behind the barrier and
low foam ones at the edge), DRS boards, direction blocks of foam, pictures painted on the run-off and foam
blocks with a sold picture.

marks in the measured file: [x, z, "tall" or "low", text] with text 300, 200, 150, 100, 50, DRS, ARROW or
BLOCK (a direction block without a picture).
Banner kinds: "painted" (painted, found by itself near `at` or laid along the verge) and "foam"."""
import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

import scenery as sc
import venue as vn

LOW = ("300", "200", "150", "100", "50", "DRS", "ARROW", "BLOCK")
TALL = ("300", "200", "150", "100", "50", "DRS")
RATIO = {"8:1": 8.0, "4:1": 4.0, "1:1": 1.0}


def picture():
    """Eight low boards above, six upright ones below."""
    image = Image.new("RGB", (1024, 1024), (24, 25, 28))
    pen = ImageDraw.Draw(image)
    for k, text in enumerate(LOW):
        x, y = k % 4 * 256, k // 4 * 128
        if text == "ARROW" or text == "BLOCK":
            a, b = ((196, 30, 38), (240, 240, 238)) if text == "ARROW" else ((240, 240, 238), (196, 30, 38))
            pen.rectangle([x, y, x + 255, y + 127], fill=a)
            for q in range(-64, 256, 96):
                pen.polygon([(x + max(q, 0), y), (x + max(min(q + 48, 255), 0), y), (x + max(min(q + 96, 255), 0), y + 64), (x + max(min(q + 48, 255), 0), y + 127), (x + max(q, 0), y + 127), (x + max(min(q + 48, 255), 0), y + 64)], fill=b)
            continue
        green = text == "DRS"
        pen.rectangle([x, y, x + 255, y + 127], fill=(14, 116, 58) if green else (244, 196, 24))
        pen.rectangle([x + 5, y + 5, x + 250, y + 122], outline=(246, 246, 244) if green else (20, 20, 22), width=5)
        pen.text((x + 128, y + 66), text, fill=(246, 246, 244) if green else (20, 20, 22), font=vn.font(96), anchor="mm")
    for k, text in enumerate(TALL):
        x, wide = k * 170, 166
        green = text == "DRS"
        pen.rectangle([x, 260, x + wide, 770], fill=(14, 116, 58) if green else (240, 240, 236))
        pen.rectangle([x + 5, 265, x + wide - 5, 765], outline=(246, 246, 244) if green else (20, 20, 22), width=5)
        for i, c in enumerate(text):
            pen.text((x + wide / 2, 260 + 510 * (i + 0.5) / len(text)), c, fill=(246, 246, 244) if green else (16, 16, 18), font=vn.font(170), anchor="mm")
    pen.rectangle([0, 780, 1023, 1023], fill=(226, 228, 228))          # plain foam
    return image


def materials(out):
    out["TRACK_SIGNS"] = (picture(), None, 0.8, 400)


def cell(text, tall):
    if tall:
        k = TALL.index(text)
        u0, u1, v0, v1 = k * 170 / 1024, (k * 170 + 166) / 1024, 260 / 1024, 770 / 1024
    else:
        k = LOW.index(text)
        u0, u1, v0, v1 = (k % 4) / 4 + .002, (k % 4 + 1) / 4 - .002, k // 4 / 8 + .002, (k // 4 + 1) / 8 - .002
    return [[u0, v1], [u1, v1], [u1, v0], [u0, v0]]


def foam(wide, high, deep, front=None):
    """A foam block looking towards +z; front: the cell of the picture sheet on both faces, None leaves them for a sold picture."""
    w, plain, out = wide / 2, [0.5, 0.88], []
    sides = [[[w, 0, 0], [w, 0, -deep], [w, high, -deep], [w, high, 0]], [[-w, 0, -deep], [-w, 0, 0], [-w, high, 0], [-w, high, -deep]], [[-w, high, 0], [w, high, 0], [w, high, -deep], [-w, high, -deep]]]
    out.append(sc.quads(sides, [[plain] * 4] * 3))
    faces = [[[-w, 0, 0], [w, 0, 0], [w, high, 0], [-w, high, 0]], [[w, 0, -deep], [-w, 0, -deep], [-w, high, -deep], [w, high, -deep]]]
    out.append(sc.quads(faces, [front or [plain] * 4] * 2))
    return out


def tall_board(text):
    """An upright board on a post, looking towards +z."""
    return {"TRACK_SIGNS": [sc.quads([[[-0.29, 1.25, 0], [0.29, 1.25, 0], [0.29, 2.95, 0], [-0.29, 2.95, 0]]], [cell(text, True)])],
            "DARK_STEEL": [sc.block([-0.31, 1.22, -0.1], [0.31, 2.98, -0.01], bottom=True), sc.block([-0.045, -0.4, -0.09], [0.045, 1.25, -0.02])]}


def build_marks(c):
    """The boards of the measured file, turned to the driver; nudged off the road and out of the barrier."""
    count = 0
    for x, z, kind, text in c.measured.data["marks"] if c.measured and "marks" in c.measured else []:
        p = np.array([float(x), float(z)])
        i = c.tree.query(p)[1]
        out = p - c.path[i]
        off = np.hypot(*out)
        out /= max(off, 1e-6)
        low = kind == "low"
        limit = c.half + (1.4 if low else 1.8)
        if off < limit:
            p, off = c.path[i] + out * limit, limit
        if low:
            for _ in range(60):          # in front of the barrier
                if c.free.buffer(-0.45).contains(Point(p)) or off <= limit:
                    break
                off -= 0.15
                p = c.path[i] + out * off
        else:
            for _ in range(80):          # behind it
                if not c.free.buffer(0.25).contains(Point(p)):
                    break
                off += 0.15
                p = c.path[i] + out * off
        turn = np.arctan2(*-c.ahead[i])
        if low:
            c.drop({"TRACK_SIGNS": foam(1.7, 0.85, 0.5, cell(text, False))}, *p, turn)
        else:
            c.drop(tall_board(text), *p, turn)
        count += 1
    if count:
        print(f"  {count} distance, DRS and direction boards")


def paint_rows(c, corners, high=0.035, step=1.6):
    """A picture on the ground between four corners (near left, near right, far right, far left as it is read), bent over the ground as built."""
    a, b, d, e = (np.array(q, float) for q in corners)
    n = max(2, int(np.ceil(max(np.hypot(*(b - a)), np.hypot(*(d - e))) / step)) + 1)
    m = max(2, int(np.ceil(np.hypot(*(e - a)) / step)) + 1)
    u, v = np.linspace(0, 1, n), np.linspace(0, 1, m)
    grid = ((a[None, None] * (1 - u)[None, :, None] + b[None, None] * u[None, :, None]) * (1 - v)[:, None, None] + (e[None, None] * (1 - u)[None, :, None] + d[None, None] * u[None, :, None]) * v[:, None, None])
    flat = grid.reshape(-1, 2)
    y = np.max([c.surface(flat + shift) for shift in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5))], 0) + high
    place = np.c_[flat[:, 0], y, flat[:, 1]].reshape(m, n, 3)
    cells = np.stack([place[:-1, :-1], place[:-1, 1:], place[1:, 1:], place[1:, :-1]], 2).reshape(-1, 4, 3)
    U, V = np.meshgrid(u, 1 - v)
    uv = np.stack([U, V], -1)
    uv = np.stack([uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]], 2).reshape(-1, 4, 2)
    if np.cross(cells[0, 1] - cells[0, 0], cells[0, 3] - cells[0, 0])[1] < 0:
        cells, uv = cells[:, ::-1], uv[:, ::-1]
    return sc.quads(cells, uv)


def ground(c, b):
    """A picture painted beside the road.
    along (m0, m1, side, gap, deep): a strip of copies on the verge, read from the road.
    Otherwise the best place near `at` on `side`: wide and deep (metres) for a driver who comes towards it."""
    shape = b.get("shape", "4:1")
    ratio, nodes = RATIO[shape], []
    off_limits = unary_union([c.road.buffer(0.9), c.pit.buffer(1.0), c.gravel.buffer(0.6)])
    if "along" in b:
        m0, m1, side, gap, deep = b["along"]
        long = deep * ratio
        for m in np.arange(m0 + long / 2, m1 - long / 2 + 0.1, long + b.get("rest", 1.5)):
            i, j = c.at(m - long / 2), c.at(m + long / 2)
            near, far = (np.array([c.path[k] + c.unit[k] * side * (c.half + d) for k in (i, j)]) for d in (gap, gap + deep))
            corners = [near[0], near[1], far[1], far[0]] if side < 0 else [near[1], near[0], far[0], far[1]]
            if not c.free.buffer(-0.3).difference(off_limits).contains(Polygon(corners).buffer(0)):
                continue
            nodes.append(paint_rows(c, corners))
    else:
        hard = unary_union([c.tarmac, c.paint, *c.coats.values()]).buffer(0.4)
        open_ = c.free.buffer(-1.0).difference(off_limits)
        i, best = c.at(b["at"]), None
        ahead, right = c.ahead[i] / np.hypot(*c.ahead[i]), c.unit[i]
        for share in (1.0, 0.8, 0.62, 0.48, 0.36):
            wide, deep = b.get("wide", 18.0) * share, b.get("deep", 11.0) * share
            for go in np.arange(6, b.get("reach", 130), 4.0):
                for off in np.arange(-30 if b.get('both') else 0, 60, 2.0):
                    p = c.path[i] + ahead * go + right * b["side"] * off
                    q = [p - right * wide / 2 - ahead * deep / 2, p + right * wide / 2 - ahead * deep / 2, p + right * wide / 2 + ahead * deep / 2, p - right * wide / 2 + ahead * deep / 2]
                    whole = Polygon(q)
                    if not open_.contains(whole):
                        continue
                    firm = whole.intersection(hard).area / whole.area
                    if 0.03 < firm < 0.95:          # half on grass looks torn
                        continue
                    score = share * 1.2 + firm * 0.8 - go / 160 - off / 80
                    if best is None or score > best[0]:
                        best = score, q, firm
        if best:
            nodes.append(paint_rows(c, best[1]))
            middle = np.mean(best[1], 0)
            print(f"  {b['slot']}: {np.hypot(*(np.subtract(best[1][1], best[1][0]))):.0f} m wide, {(middle - c.path[i]) @ ahead:.0f} m on and {(middle - c.path[i]) @ right:.0f} m right of {b['at']}, {'paved' if best[2] > 0.5 else 'grass'}")
    if not nodes:
        print("  no room on the ground for", b["slot"])
        return
    c.slot(b["slot"], shape, b["place"], nodes)
    c.slots[b["slot"]].update(tone=b.get("tone"), flat=True)


def foam_blocks(c, b):
    """Foam blocks with a sold picture on both faces: spots (metre, side, metres from the edge, count)."""
    nodes, high, wide = [], b.get("size", 1.1), b.get("size", 1.1) * 4
    for m, side, gap, count in b["spots"]:
        for k in range(count):
            i = c.at(m)
            p = c.path[i] + c.unit[i] * side * (c.half + gap + wide / 2 + k * (wide + 0.25))
            area = Point(p).buffer(wide / 2)
            if not c.free.contains(area) or c.pit.buffer(1).intersects(area):
                continue
            look = np.arctan2(*(c.path[c.at(m - 45)] - p))          # towards the cars that arrive
            y = float(np.max(c.surface([p, p + c.unit[i], p - c.unit[i]])))
            c.drop({"TRACK_SIGNS": foam(wide, high, 0.9)}, *p, look, y - 0.02)
            w = wide / 2 - 0.05
            face = sc.quads([[[-w, 0.05, 0.02], [w, 0.05, 0.02], [w, high - 0.05, 0.02], [-w, high - 0.05, 0.02]], [[w, 0.05, -0.92], [-w, 0.05, -0.92], [-w, high - 0.05, -0.92], [w, high - 0.05, -0.92]]], [[[0, 1], [1, 1], [1, 0], [0, 0]]] * 2)
            nodes.append(sc.moved(face, p[0], y, p[1], look))
            solid = sc.block([-wide / 2, -0.3, -0.9], [wide / 2, high, 0.0])
            c.add_solid("barrier_tyres", sc.moved(solid, p[0], y, p[1], look))
    if not nodes:
        print("  no room for the foam blocks", b["slot"])
        return
    c.slot(b["slot"], "4:1", b["place"], nodes)
    c.slots[b["slot"]]["tone"] = b.get("tone")


def end_blocks(c):
    """An orange foam block where a section of boards begins and ends."""
    for b in c.spec["banners"]:
        for a, z, side in c.stretches(b):
            for m in (a, z):
                p, _ = c.edge_of_track(m, side)
                if p is not None:
                    i = c.at(m)
                    c.drop({"FOAM_ORANGE": [sc.block([-0.55, -0.1, -0.75], [0.55, 1.14, 0.75])]}, *(p - c.unit[i] * side * 0.35), np.arctan2(*-c.ahead[i]))


def grid_lines(c):
    """The yellow lines that show a driver how far to roll into the starting place."""
    start, pole = c.start_line, c.spec.get("pole", 1)
    for i in range(c.spec["grid"]):
        x, z = start - 6.6 - 8 * i, (2.6 if i % 2 == 0 else -2.6) * pole
        inner = z - np.sign(z) * 1.3
        c.add("GRID_YELLOW", paint_rows_on_road(c, x, inner - 1.15, inner + 1.15))


def paint_rows_on_road(c, x, z0, z1, wide=0.16):
    y = lambda a, b: float(c.road_y(a, b)) + 0.025
    p = [[x - wide / 2, y(x, z0), z0], [x - wide / 2, y(x, z1), z1], [x + wide / 2, y(x, z1), z1], [x + wide / 2, y(x, z0), z0]]
    if np.cross(np.subtract(p[1], p[0]), np.subtract(p[3], p[0]))[1] < 0:
        p = p[::-1]
    return sc.quads([p], [[[0, 0], [1, 0], [1, .1], [0, .1]]])


BUILD = {"painted": ground, "foam": foam_blocks}
