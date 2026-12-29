"""Meshes: parts are dicts with vertices (position, normal, uv) and faces, as in glb_car.py."""
import numpy as np

from .field import gradient


def part(v, f, material, group="Body", uv=None, normal=None, **more):
    v = np.asarray(v, float)
    f = np.asarray(f, int).reshape(-1, 3)
    if normal is None:
        normal = normals(v, f)
    if uv is None:
        uv = np.zeros((len(v), 2))
    return {"vertices": np.hstack([v, normal, uv]), "faces": f, "material": material, "group": group, "names": [material], "label": more.pop("label", material), **more}


def normals(v, f):
    flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for i in range(3):
        np.add.at(out, f[:, i], flat)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-15)


def split(p, value):
    """Cut a part along value = 0 (one number per vertex). Returns (below, above)."""
    v, f = p["vertices"], p["faces"]
    value = np.where(np.abs(value) < 1e-6, 1e-6, value)
    sign = value > 0
    s = sign[f]
    count = s.sum(1)
    lows, highs = [f[count == 0]], [f[count == 3]]
    mixed = np.flatnonzero((count == 1) | (count == 2))
    new = np.zeros((0, v.shape[1]))
    if len(mixed):
        g, lone = f[mixed], count[mixed] == 1
        # The corner that is alone on its side comes first.
        first = np.where(lone, s[mixed].argmax(1), (~s[mixed]).argmax(1))
        r = np.arange(len(g))
        a, b, c = g[r, first], g[r, (first + 1) % 3], g[r, (first + 2) % 3]
        edges = np.sort(np.vstack([np.stack([a, b], 1), np.stack([a, c], 1)]), axis=1)
        unique, index = np.unique(edges, axis=0, return_inverse=True)
        index = index.reshape(-1)
        t = value[unique[:, 0]] / (value[unique[:, 0]] - value[unique[:, 1]])
        new = v[unique[:, 0]] * (1 - t[:, None]) + v[unique[:, 1]] * t[:, None]
        n = new[:, 3:6]
        new[:, 3:6] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        ab, ac = index[:len(g)] + len(v), index[len(g):] + len(v)
        tip = np.stack([a, ab, ac], 1)
        rest = np.vstack([np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)])
        both = np.r_[lone, lone]
        highs += [tip[lone], rest[~both]]
        lows += [tip[~lone], rest[both]]
    all_v = np.vstack([v, new])
    edge = np.r_[np.zeros(len(v), bool), np.ones(len(new), bool)]
    return tuple(_pack(p, all_v, np.vstack(fs), edge) for fs in (lows, highs))


def _pack(p, v, f, edge):
    used, index = np.unique(f, return_inverse=True)
    return {**p, "vertices": v[used], "faces": index.reshape(-1, 3), "edge": edge[used]}


def select(p, keep):
    """Faces chosen by a mask."""
    return _pack(p, p["vertices"], p["faces"][keep], p.get("edge", np.zeros(len(p["vertices"]), bool)))


def border(p, only_cut=True):
    """Directed edges along the rim of a part; with `only_cut` just the last cut."""
    f = p["faces"]
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = len(p["vertices"])
    key, back = e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]
    e = e[~np.isin(key, back)]
    if only_cut:
        e = e[p["edge"][e].all(1)]
    return e


def rim(p, depth, material=None, direction=None, only_cut=True):
    """A wall along the cut edge, going `depth` inwards."""
    e = border(p, only_cut)
    # The middle of the car is no edge: the other half goes on there.
    e = e[~(np.abs(p["vertices"][e, 0]) < 1e-4).all(1)] if len(e) and only_cut else e
    if not len(e):
        return None
    used, index = np.unique(e, return_inverse=True)
    index = index.reshape(-1, 2)
    top = p["vertices"][used]
    way = -top[:, 3:6] if direction is None else np.tile(np.asarray(direction, float), (len(top), 1))
    low = top[:, :3] + way * depth
    n = len(used)
    f = np.vstack([np.stack([index[:, 1], index[:, 0], index[:, 0] + n], 1), np.stack([index[:, 1], index[:, 0] + n, index[:, 1] + n], 1)])
    out = part(np.vstack([top[:, :3], low]), f, material or p["material"], p["group"])
    return out


def shifted(p, by, material=None):
    """The same surface moved along its normals."""
    v = p["vertices"].copy()
    v[:, :3] += v[:, 3:6] * by
    return {**p, "vertices": v, "material": material or p["material"], "label": material or p["label"]}


def mirrored(p):
    v = p["vertices"].copy()
    v[:, [0, 3]] *= -1
    group = {"LF": "RF", "LR": "RR", "RF": "LF", "RR": "LR"}.get(p["group"], p["group"])
    return {**p, "vertices": v, "faces": p["faces"][:, ::-1], "group": group, "side": -p.get("side", 1)}


def both(parts):
    return parts + [mirrored(p) for p in parts]


def placed(p, at=(0, 0, 0), turn=None, scale=1.0):
    v = p["vertices"].copy()
    scale = np.asarray(scale, float)
    if turn is not None:
        v[:, :3] = (v[:, :3] * scale) @ turn.T
        v[:, 3:6] = v[:, 3:6] @ turn.T
    else:
        v[:, :3] *= scale
    v[:, :3] += np.asarray(at, float)
    return {**p, "vertices": v}


def join(parts):
    offsets = np.cumsum([0] + [len(p["vertices"]) for p in parts])
    return {**parts[0], "vertices": np.vstack([p["vertices"] for p in parts]), "faces": np.vstack([p["faces"] + o for p, o in zip(parts, offsets)])}


def tidy(p, cell=0.0012):
    """Join corners closer than about `cell` that lie on the same side; removes slivers left by cuts."""
    v = p["vertices"]
    key = np.round(v[:, :3] / cell).astype(np.int64)
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    f = index.reshape(-1)[p["faces"]]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    kept = v[first].copy()
    # Corners on the middle plane stay on it, or a crack opens between the halves.
    middle = np.bincount(index.reshape(-1), np.abs(v[:, 0]) < 1e-4) > 0
    kept[middle, 0] = 0
    kept[middle, 3] = 0
    out = {**p, "vertices": kept, "faces": f}
    out.pop("edge", None)
    return out


def field_normals(p, field, pull=0.35):
    """Corner normals taken from the field a little inside each face: hard edges stay hard."""
    v, f = p["vertices"], p["faces"]
    corners = v[f][:, :, :3]
    middle = corners.mean(1, keepdims=True)
    at = (corners + pull * (middle - corners)).reshape(-1, 3)
    n = gradient(field, at)
    flat = np.repeat(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), 3, axis=0)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-15)
    bad = (n * flat).sum(1) < 0.3
    n[bad] = flat[bad]
    rows = np.hstack([corners.reshape(-1, 3), n, v[f.reshape(-1), 6:8]])
    key = np.hstack([np.round(rows[:, :3], 5), np.round(rows[:, 3:6], 2), np.round(rows[:, 6:], 5)])
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return {**p, "vertices": rows[first], "faces": index.reshape(-1, 3)}
