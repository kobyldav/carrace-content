"""Places for sold logos: pictures lying on the finished bodywork, one mesh and one atlas for the whole car.

A slot is (name, words for the list, shape, [(centre, way, width, turn), ...]); the way points out of the body.
With `both` the same picture sits on the other side as well, never mirrored.
"""
import numpy as np

from .fittings import axes_of
from .part import join, part

SHAPES = {"8:1": 8, "4:1": 4, "1:1": 1}
PIXELS = {"8:1": (512, 64), "4:1": (512, 128), "1:1": (256, 256)}
ATLAS = 2048


def layout(slots):
    """Rectangle (x, y, w, h in pixels) of every slot, packed in rows."""
    out, x, y, tall = {}, 0, 0, 0
    for name, _, shape, *_ in sorted(slots, key=lambda s: -PIXELS[s[2]][1]):
        w, h = PIXELS[shape]
        if tall != h or x + w + 8 > ATLAS:
            x, y, tall = 0, y + (tall + 8 if tall else 0), h
        out[name] = [x + 4, y + 4, w, h]
        x += w + 8
    height = y + tall + 8
    size = [ATLAS, int(2 ** np.ceil(np.log2(height)))]
    if height > ATLAS:
        raise SystemExit("too many sponsor places for one picture")
    return out, size


class Surface:
    """Ray casts on the finished model."""

    def __init__(self, parts):
        from embreex import rtcore_scene as rtcs
        from embreex.mesh_construction import TriangleMesh
        self.scene = rtcs.EmbreeScene()
        self.tri = np.vstack([p["vertices"][p["faces"], :3] for p in parts]).astype(np.float32)
        TriangleMesh(self.scene, self.tri)

    def hit(self, start, way):
        way = np.tile(way, (len(start), 1)).astype(np.float32)
        out = self.scene.run(np.asarray(start, np.float32), way, output=1)
        far = np.where(out["geomID"] >= 0, out["tfar"], np.nan)
        return far


def place(surface, centre, way, width, turn, ratio, rect, size, reach=.25, lift=.0020, grid=.024, name=""):
    a, b, way = axes_of(way, (0, 1, 0) if abs(way[1]) < .9 * np.linalg.norm(way) else (0, 0, 1) if (centre[2] < .6) == (way[1] > 0) else (0, 0, -1))
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    a, b = a * c + b * s, b * c - a * s
    height = width / ratio
    nx, ny = max(2, int(np.ceil(width / grid)) + 1), max(2, int(np.ceil(height / grid)) + 1)
    u, v = np.meshgrid(np.linspace(-.5, .5, nx), np.linspace(.5, -.5, ny))
    flat = np.asarray(centre, float) + u.reshape(-1, 1) * width * a + v.reshape(-1, 1) * height * b
    far = surface.hit(flat + way * reach, -way)
    # The seam along the middle of the car can swallow a ray: ask again right beside it.
    for shift in (.002, -.002):
        again = surface.hit(flat + a * shift + way * reach, -way)
        far = np.fmin(far, again) if shift > 0 else np.where(np.isnan(far), again, far)
    middle = np.nanmedian(far)
    lost = np.isnan(far) | (np.abs(far - middle) > max(.05, width * .22))
    if lost.all():
        print("  %s: misses the body" % name)
        return None
    if lost.any():
        print("  %s: %d of %d points beside the surface" % (name, lost.sum(), len(far)))
    far = np.where(lost, middle, far)
    grid_far = far.reshape(ny, nx)
    step = max(np.abs(np.diff(grid_far, axis=0)).max(initial=0), np.abs(np.diff(grid_far, axis=1)).max(initial=0))
    if step > grid * 1.3:
        print("  %s: a step of %.0f mm under the picture" % (name, step * 1000))
    points = flat + way * (reach - far)[:, None]
    i, j = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    k = (i * nx + j).ravel()
    faces = np.vstack([np.stack([k, k + nx, k + nx + 1], 1), np.stack([k, k + nx + 1, k + 1], 1)])
    x, y, w, h = rect
    uv = np.column_stack([(x + (u.ravel() + .5) * w) / size[0], (y + (.5 - v.ravel()) * h) / size[1]])
    p = part(points, faces, "SPONSORS", uv=uv)
    if (p["vertices"][:, 3:6] @ way).sum() < 0:
        p["faces"] = p["faces"][:, ::-1]
        p["vertices"][:, 3:6] *= -1
    p["vertices"][:, :3] += p["vertices"][:, 3:6] * lift
    return p


def build(slots, parts):
    """One part for all places and the description for car.json."""
    rects, size = layout(slots)
    surface = Surface(parts)
    out, rows = [], []
    for name, words, shape, spots, *flags in slots:
        for centre, way, width, turn in spots:
            sides = [1, -1] if "both" in flags else [1]
            for s in sides:
                p = place(surface, np.array(centre, float) * [s, 1, 1], np.array(way, float) * [s, 1, 1], width, turn * s, SHAPES[shape], rects[name], size, name=name)
                if p is not None:
                    out.append(p)
        rows.append({"slot": name, "place": words, "shape": shape, "rect": rects[name]})
    return join(out), {"size": size, "banners": rows}


def numbered(slots):
    """A test atlas with the number and name of each place, for the picture in SLOTS.md."""
    from PIL import Image, ImageDraw
    from .textures import font
    rects, size = layout(slots)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    colours = {"8:1": (20, 90, 200), "4:1": (190, 40, 30), "1:1": (20, 130, 70)}
    for i, (name, _, shape, *_) in enumerate(slots):
        x, y, w, h = rects[name]
        d.rounded_rectangle([x, y, x + w, y + h], min(w, h) * .12, fill=(*colours[shape], 255), outline=(255, 255, 255, 255), width=4)
        d.text((x + w / 2, y + h / 2), str(i + 1), font=font(h * .72 if shape != "1:1" else h * .5), fill=(255, 255, 255, 255), anchor="mm")
    return im
