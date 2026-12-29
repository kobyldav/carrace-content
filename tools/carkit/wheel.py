"""Wheels: tyre, rim, spokes, brakes. Built for the left side (outer face at -x) around the hub."""
import numpy as np

from .field import rotation, spline
from .part import placed
from .solid import block, lathe, sheet  # noqa


def tyre(radius, width, rim_radius, group, bulge=0.012, steps=64):
    """Tread band with its own picture (TREAD), side walls with lettering (SIDEWALL)."""
    w, r, q = width / 2, radius, rim_radius
    shoulder = min(0.022, (r - q) * 0.3)
    tread = [(-w + shoulder * 0.55, r - 0.0045), (-w * 0.55, r - 0.0012), (0, r), (w * 0.55, r - 0.0012), (w - shoulder * 0.55, r - 0.0045)]
    # Four blocks of the picture round the wheel.
    out = [lathe(tread, "TIRE_TREAD", steps, sharp=60, uv_turns=round(2 * np.pi * r / 0.30), group=group)]
    for s in (-1, 1):
        wall = spline([(0, w - shoulder * 0.55, r - 0.0045), (0.12, w - shoulder * 0.12, r - 0.014), (0.3, w + bulge * 0.6, r - (r - q) * 0.30), (0.55, w + bulge, r - (r - q) * 0.52), (0.85, w + bulge * 0.35, q + 0.012), (1.0, w - 0.006, q - 0.001)])
        t = np.array([0, 0.06, 0.12, 0.3, 0.55, 0.8, 0.92, 1.0])
        ring = wall(t)
        profile = np.column_stack([ring[:, 0] * s, ring[:, 1]])
        p = lathe(profile, "TIRE_SIDEWALL", steps, sharp=60, group=group)
        # Flat picture of the whole side wall: the ring is unrolled, twice round.
        v = p["vertices"]
        v[:, 6] = v[:, 6] * 2 * -s
        v[:, 7] = np.clip((r - np.hypot(v[:, 1], v[:, 2])) / (r - q), 0, 1)
        out.append(p)
    return [outward_ring(p) for p in out]


def outward_ring(p):
    """Rings turned about x: the skin faces away from the middle of the tyre."""
    from .solid import flipped
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    m = c.mean(1)
    rad = np.hypot(m[:, 1], m[:, 2])
    mid = (np.hypot(v[:, 1], v[:, 2]).max() * 0.86)
    away = np.stack([m[:, 0], m[:, 1] / rad * (rad - mid), m[:, 2] / rad * (rad - mid)], 1)
    return flipped(p) if (n * away).sum() < 0 else p


def around(p, count, start=0.0):
    return [placed(p, turn=rotation(x=start + 360 / count * i)) for i in range(count)]


def barrel(rim, width, group, material="RIM", lip=0.012, steps=64):
    """The rim itself: outer lip, well, inner lip."""
    w = width / 2
    outside = [(-w - 0.004, rim + 0.012), (-w - 0.006, rim + 0.004), (-w - 0.001, rim - 0.002), (-w + 0.012, rim - lip), (-w + 0.035, rim - lip - 0.012), (w * 0.2, rim - 0.034), (w - 0.012, rim - 0.016), (w, rim + 0.004)]
    from .solid import flipped
    out = []
    # The well behind the spokes stays in the shade, so that the spokes stand out.
    for points, name in ((outside[:4], material), (outside[3:], "RIM_SECOND")):
        p = lathe(points, name, steps, sharp=40, group=group)
        v, f = p["vertices"], p["faces"]
        c = v[f][:, :, :3]
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        m = c.mean(1)
        # Seen from inside the wheel.
        out.append(flipped(p) if (n[:, 1] * m[:, 1] + n[:, 2] * m[:, 2]).sum() > 0 else p)
    return out


def spoke(rows, group, material="RIM", sharp=45):
    """One spoke from rows of (radius, half width, front x, back x, chamfer, sideways shift)."""
    out = []
    for r, half, front, back, c, shift in rows:
        out.append([(back, r, shift - half * 0.8), (front + c, r, shift - half), (front, r, shift - half + c), (front, r, shift + half - c), (front + c, r, shift + half), (back, r, shift + half * 0.8)])
    p = sheet(np.array(out), material, sharp=sharp, group=group)
    v, f = p["vertices"], p["faces"]
    c = v[f][:, :, :3]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    from .solid import flipped
    return flipped(p) if (n[:, 0]).sum() > 0 else p


def centre_lock(front, group, material="LOCK", radius=0.036):
    """A single wheel nut."""
    nut = lathe([(front, radius * 1.25), (front - 0.012, radius * 1.2), (front - 0.014, radius), (front - 0.036, radius * 0.92), (front - 0.040, radius * 0.84), (front - 0.040, radius * 0.6), (front - 0.020, radius * 0.55), (front - 0.020, 0)], material, 24, sharp=30, group=group)
    from .solid import flipped
    v, f = nut["vertices"], nut["faces"]
    c = v[f][:, :, :3]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    if n[:, 0].sum() > 0:
        nut = flipped(nut)
    lug = block((0.012, 0.010, 0.014), material, 0.002, 1, (front - 0.036, radius * 0.72, 0), group=group)
    return [nut] + around(lug, 6)


def bolts(front, circle, count, group, material="LOCK", radius=0.010):
    from .solid import flipped
    b = lathe([(front, radius * 1.3), (front - 0.006, radius), (front - 0.018, radius * 0.95), (front - 0.018, 0)], material, 6, sharp=20, group=group)
    v, f = b["vertices"], b["faces"]
    c = v[f][:, :, :3]
    if np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])[:, 0].sum() > 0:
        b = flipped(b)
    return around(placed(b, (0, circle, 0)), count)


def disc(radius, x, group, thickness=0.032, drilled=True, hat=0.085, steps=48):
    """Brake disc with a bell; the drillings are in the picture DISC."""
    t = thickness / 2
    out = []
    for s in (-1, 1):
        p = lathe([(x + s * t, hat), (x + s * t, radius)], "DISC", steps, sharp=30, group=group)
        v = p["vertices"]
        v[:, 6:8] = 0.5 + v[:, 1:3] / radius * 0.5
        v[:, 3:6] = [s, 0, 0]
        n = np.cross(v[p["faces"][:, 1], :3] - v[p["faces"][:, 0], :3], v[p["faces"][:, 2], :3] - v[p["faces"][:, 0], :3])[:, 0].sum()
        if n * s < 0:
            p["faces"] = p["faces"][:, ::-1]
        out.append(p)
    edge = lathe([(x - t, radius), (x + t, radius)], "DISC_EDGE", steps, group=group)
    bell = lathe([(x - t, hat), (x - t - 0.02, hat * 0.95), (x - t - 0.024, hat * 0.85), (x - t - 0.024, 0.03)], "DISC_BELL", 24, group=group)
    fix = []
    from .solid import flipped
    for p in (edge, bell):
        v, f = p["vertices"], p["faces"]
        c = v[f][:, :, :3]
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        m = c.mean(1)
        good = (n[:, 1] * m[:, 1] + n[:, 2] * m[:, 2]).sum() - n[:, 0].sum() * 0.1 > 0
        fix.append(p if good else flipped(p))
    return out + fix


def caliper(radius, x, angle, group="Body", material="CALIPER", width=0.085, span=68):
    """Fixed caliper round the edge of a disc; `angle` 0 is behind the hub, 180 before it (degrees)."""
    a = np.radians(np.linspace(-span / 2, span / 2, 9))
    out = []
    for i, t in enumerate(a):
        end = 1 - (abs(t) / a[-1]) ** 6 * 0.35
        r0, r1, w = radius * 0.70, radius * 0.985 + 0.028 * end, width / 2 * (0.86 + 0.14 * end)
        ring = [(-w, r0), (-w, r1 - 0.02), (-w + 0.016, r1), (w - 0.016, r1), (w, r1 - 0.02), (w, r0), (-w, r0)]
        out.append([(x + px, r * np.sin(t), r * np.cos(t)) for px, r in ring])
    rows = np.array(out)
    ends = [np.repeat(rows[k].mean(0)[None, None], 7, 1) for k in (0, -1)]
    from .solid import outward
    p = outward(sheet(np.concatenate([ends[0], rows, ends[1]]), material, sharp=40, group=group))
    return placed(p, turn=rotation(x=-angle))
