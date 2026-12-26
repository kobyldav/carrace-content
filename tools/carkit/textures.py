"""Pictures for the cars, all drawn here: tyres, carbon, leather, dials, screens, badges."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = "/usr/share/fonts/opentype/inter/"


def font(size, name="Inter-Bold"):
    return ImageFont.truetype(FONTS + name + ".otf", int(size))


def bumps(height, strength=2.0, wrap=True):
    """Normal map (OpenGL, green up) from a height picture 0..1."""
    h = np.asarray(height, float)
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.stack([-dx, dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return Image.fromarray(((n * .5 + .5) * 255).round().astype(np.uint8))


def noise(size, blur, seed=1):
    a = np.random.default_rng(seed).normal(size=(size, size))
    f = np.fft.fftfreq(size)[:, None] ** 2 + np.fft.fftfreq(size)[None] ** 2
    a = np.fft.ifft2(np.fft.fft2(a) * np.exp(-f * (2 * np.pi * blur) ** 2 / 2)).real
    return (a - a.min()) / np.ptp(a)


def grey(a, tint=(1, 1, 1)):
    a = np.clip(np.asarray(a)[..., None] * np.array(tint) * 255, 0, 255)
    return Image.fromarray(a.astype(np.uint8))


def carbon(size=256, cells=16):
    y, x = np.mgrid[0:size, 0:size]
    c = size // cells
    i, j = x // c, y // c
    over = ((i + j) % 4) < 2
    across = np.where(over, (x % c) / c, (y % c) / c)
    shade = np.where(over, .115, .062) + .040 * np.sin(across * np.pi) + .010 * noise(size, .7)
    height = np.where(over, np.sin((x % (2 * c)) / (2 * c) * np.pi), np.sin((y % (2 * c)) / (2 * c) * np.pi))
    return grey(shade, (1, 1, 1.03)), bumps(height, .5)


def suede(size=256, tone=.09, tint=(1, 1, 1.03)):
    n = .6 * noise(size, 1.0) + .4 * noise(size, 6, 2)
    return grey(tone * (.65 + .7 * n), tint), bumps(noise(size, .8, 3), 1.4)


def leather(size=256, tone=.075, tint=(1, 1, 1)):
    from scipy.spatial import cKDTree
    p = np.random.default_rng(4).random((900, 2)) * size
    p = np.vstack([p + [a * size, b * size] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    y, x = np.mgrid[0:size, 0:size]
    d, _ = cKDTree(p).query(np.stack([x.ravel(), y.ravel()], 1), 2)
    edge = np.clip((d[:, 1] - d[:, 0]).reshape(size, size) / 3, 0, 1)
    return grey(tone * (.72 + .28 * edge), tint), bumps(edge, .9)


def plastic(size=128, tone=.07):
    n = noise(size, .9, 6)
    return grey(tone * (.85 + .3 * n)), bumps(n, .9)


def carpet(size=256, tone=.045):
    n = noise(size, .6, 7)
    return grey(tone * (.4 + 1.2 * n)), bumps(n, 3)


def grille(size=128, style="hex"):
    """Open mesh: bright web, black holes."""
    y, x = np.mgrid[0:size, 0:size] / size
    if style == "hex":
        u, v = x * 4, y * 4
        row = np.floor(v)
        d = np.maximum(np.abs(((u + .5 * (row % 2)) % 1) - .5) * 1.0, np.abs((v % 1) - .5))
    else:
        d = np.maximum(np.abs((x * 4 % 1) - .5), np.abs((y * 4 % 1) - .5))
    web = np.clip((d - .36) / .05, 0, 1)
    return grey(.004 + .085 * web), bumps(web, 1.0)


def tread(style="semi", size=(256, 512)):
    """Tread across (u: round the tyre repeats, v: across)."""
    w, h = size                                        # w round, h across
    y, x = np.mgrid[0:h, 0:w]
    a = np.ones((h, w))
    v = y / h
    if style != "slick":
        for line, wide in {"semi": ((.27, .028), (.50, .034), (.73, .028)), "road": ((.20, .026), (.40, .034), (.60, .034), (.80, .026))}[style]:
            a *= np.clip((np.abs(v - line) - wide / 2) / .004, 0, 1)
        bend = lambda s: (x / w + s * (v - .5) * .9) % (.5 if style == "semi" else .25)
        outer = np.minimum(np.abs(bend(1) - .1), np.abs(bend(1) - .1 + (.5 if style == "semi" else .25)))
        side = (np.abs(v - .5) > (.27 if style == "semi" else .13)) & (np.abs(v - .5) < .47)
        a *= np.where(side, np.clip((outer - .018) / .012, 0, 1), 1)
    n = noise(512, 1.2, 8)[:h, :w] if h <= 512 else 1
    tone = .030 + .018 * n if style != "slick" else .032 + .022 * noise(512, 2.5, 9)[:h, :w]
    return grey(tone * (.25 + .75 * a)), bumps(a * .8 + .1 * n, 2.2)


def sidewall(maker, size_text, colour=(230, 230, 225), size=(1024, 128), stripe=None):
    im = Image.new("L", size, 0)
    d = ImageDraw.Draw(im)
    w, h = size
    for k, y in enumerate((.09, .12, .80, .84, .95)):
        d.line([(0, h * y), (w, h * y)], fill=70, width=1)
    f = font(h * .42, "Inter-BlackItalic")
    # The band is twice round the wheel; lettering stretches a little because the ring is wide.
    d.text((w * .27, h * .46), maker, font=f, fill=255, anchor="mm")
    d.text((w * .76, h * .42), size_text, font=font(h * .20, "Inter-SemiBold"), fill=110, anchor="mm")
    d.text((w * .76, h * .64), "RADIAL  TUBELESS", font=font(h * .11, "Inter-Medium"), fill=80, anchor="mm")
    letter = np.asarray(im, float) / 255
    base = .034 + .008 * noise(1024, 1.5, 10)[:h, :w]
    rgb = base[..., None] * np.ones(3)
    bright = np.clip((letter - .5) * 2, 0, 1)[..., None]
    rgb = rgb * (1 - bright) + bright * np.array(colour) / 255 * .82 + (letter * .06)[..., None] * (1 - bright)
    if stripe:
        band = np.clip(1 - np.abs(np.arange(h) / h - .20) / .012, 0, 1)[:, None, None]
        rgb = rgb * (1 - band) + band * np.array(stripe) / 255
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)), bumps(np.maximum(letter, 0), 1.5)


def disc(size=512, ceramic=False, holes=True):
    y, x = np.mgrid[0:size, 0:size] / size - .5
    r, t = np.hypot(x, y) * 2, np.arctan2(y, x)
    a = (.20 if ceramic else .34) + .02 * np.sin(r * 420) + (.05 * noise(size, 1.2, 11) if ceramic else 0)
    if holes:
        for k, rr in enumerate(np.linspace(.52, .93, 5)):
            step = 2 * np.pi / 24
            tt = (t + k * step * .3 + step / 2) % step - step / 2
            a = np.where(np.hypot(tt * rr, r - rr) < .016, .01, a)
    else:
        for k in range(12):
            tt = (t - k * np.pi / 6 - (r - .5) * .6 + np.pi) % (2 * np.pi) - np.pi
            a = np.where((np.abs(tt * r) < .010) & (r > .5) & (r < .95), .05, a)
    return grey(a, (1, 1, 1.02))


def dial(top, step, small, red, unit, size=512, face=(18, 18, 20), ink=(240, 240, 240), sweep=240, digits=None, accent=(225, 30, 25), name=""):
    """Clock face; `sweep` degrees from lower left to lower right."""
    s = 2
    n = size * s
    im = Image.new("RGB", (n, n), face)
    d = ImageDraw.Draw(im)
    c = n / 2
    at = lambda value, r: (c + r * c * np.sin(np.radians(-sweep / 2 + sweep * value / top)), c - r * c * np.cos(np.radians(-sweep / 2 + sweep * value / top)))
    if red:
        d.arc([c * .10, c * .10, n - c * .10, n - c * .10], -90 - sweep / 2 + sweep * red / top, -90 + sweep / 2, fill=accent, width=int(c * .045))
    for v in np.arange(0, top + small / 2, small):
        big = abs(v / step - round(v / step)) < 1e-6
        d.line([at(v, .92), at(v, .80 if big else .865)], fill=accent if red and v >= red else ink, width=int(c * (.022 if big else .009)))
    for v in np.arange(0, top + step / 2, step):
        text = str(int(round(v if digits is None else v / digits)))
        d.text(at(v, .655), text, font=font(c * (.17 if len(text) < 3 else .125), "InterDisplay-Bold"), fill=ink, anchor="mm")
    d.text((c, c * 1.34), unit, font=font(c * .078, "Inter-Medium"), fill=ink, anchor="mm")
    if name:
        d.text((c, c * .64), name, font=font(c * .075, "Inter-BoldItalic"), fill=ink, anchor="mm")
    return im.resize((size, size), Image.LANCZOS)


def clock(size=256):
    im = dial(12, 1, .2, None, "", size, face=(236, 236, 232), ink=(20, 20, 22), sweep=360, name="")
    d = ImageDraw.Draw(im)
    c = size / 2
    d.ellipse([c - 28, c - 28, c + 28, c + 28], fill=(236, 236, 232))
    for deg, r, w in ((305, .45, 5), (50, .68, 3)):
        a = np.radians(deg)
        d.line([(c, c), (c + r * c * np.sin(a), c - r * c * np.cos(a))], fill=(20, 20, 22), width=w)
    return im


def screen_map(size=(512, 192), accent=(210, 60, 40), title="ROUTE"):
    im = Image.new("RGB", size, (12, 14, 18))
    d = ImageDraw.Draw(im)
    w, h = size
    rng = np.random.default_rng(3)
    for k in range(7):
        y = h * (k + .5) / 7
        d.line([(w * .32, y), (w, y + rng.integers(-24, 24))], fill=(34, 40, 48), width=3)
        x = w * (.36 + k * .1)
        d.line([(x, 0), (x + rng.integers(-40, 40), h)], fill=(34, 40, 48), width=3)
    pts = [(w * .40, h * .95), (w * .47, h * .70), (w * .62, h * .62), (w * .68, h * .35), (w * .86, h * .24), (w * .92, 0)]
    d.line(pts, fill=accent, width=6, joint="curve")
    d.polygon([(w * .62, h * .54), (w * .60, h * .68), (w * .64, h * .68)], fill=(240, 240, 240))
    d.rectangle([0, 0, w * .30, h], fill=(20, 22, 27))
    for i, t in enumerate((title, "CAR", "AUDIO", "TRACK")):
        d.text((w * .05, h * (.17 + .22 * i)), t, font=font(h * .10, "Inter-SemiBold"), fill=(235, 235, 235) if i == 0 else (130, 134, 142), anchor="lm")
    d.rectangle([0, h * .08, 5, h * .26], fill=accent)
    return im


def screen_car(size=(320, 192), accent=(210, 60, 40), lines=("DAMPERS", "DIFF", "TC", "WING")):
    im = Image.new("RGB", size, (10, 11, 14))
    d = ImageDraw.Draw(im)
    w, h = size
    d.rounded_rectangle([w * .38, h * .12, w * .62, h * .88], 26, outline=(200, 204, 210), width=3)
    d.rounded_rectangle([w * .41, h * .32, w * .59, h * .66], 12, outline=(110, 114, 122), width=2)
    for x in (.33, .64):
        for y in (.18, .66):
            d.rounded_rectangle([w * x, h * y, w * (x + .035), h * (y + .17)], 4, fill=accent)
    for i, t in enumerate(lines):
        x, y = (.17 if i % 2 == 0 else .83), (.26 if i < 2 else .74)
        d.text((w * x, h * y), t, font=font(h * .085, "Inter-SemiBold"), fill=(215, 218, 224), anchor="mm")
    return im


def speaker(size=128):
    y, x = np.mgrid[0:size, 0:size] / size
    d = np.hypot((x * 16 % 1) - .5, (y * 16 % 1) - .5)
    return grey(np.where(d < .28, .01, .16))


def badge(name, letters, field=(120, 14, 18), metal=(214, 188, 120), size=256, shape="shield", mark=None):
    """Our own maker's badges, not those of real makers."""
    s = 4
    n = size * s
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if shape == "shield":
        ring = lambda k: [(n * (.5 + a * k), n * (.5 + b * k)) for a, b in ((-.40, -.44), (.40, -.44), (.40, .05), (.27, .28), (0, .47), (-.27, .28), (-.40, .05))]
        d.polygon(ring(1), fill=metal), d.polygon(ring(.92), fill=field)
        d.polygon([ring(.92)[0], ring(.92)[1], (n * .868, n * .30), (n * .132, n * .30)], fill=metal)
        d.text((n * .5, n * .205), name, font=font(n * .115, "InterDisplay-Bold"), fill=(16, 14, 12), anchor="mm")
        d.text((n * .5, n * .55), letters, font=font(n * .34, "InterDisplay-BlackItalic"), fill=metal, anchor="mm")
    elif shape == "round":
        d.ellipse([n * .03, n * .03, n * .97, n * .97], fill=metal), d.ellipse([n * .06, n * .06, n * .94, n * .94], fill=(18, 18, 20))
        d.ellipse([n * .22, n * .22, n * .78, n * .78], fill=metal), d.ellipse([n * .24, n * .24, n * .76, n * .76], fill=field)
        d.text((n * .5, n * .14), name, font=font(n * .10, "InterDisplay-Bold"), fill=metal, anchor="mm")
        d.text((n * .5, n * .5), letters, font=font(n * .26, "InterDisplay-BlackItalic"), fill=(245, 245, 245), anchor="mm")
    else:
        d.rounded_rectangle([n * .02, n * .30, n * .98, n * .70], n * .06, fill=metal)
        d.rounded_rectangle([n * .04, n * .32, n * .96, n * .68], n * .05, fill=field)
        d.text((n * .5, n * .5), name, font=font(n * .15, "InterDisplay-BlackItalic"), fill=metal, anchor="mm")
    return im.resize((size, size), Image.LANCZOS)


def script(text, ink=(20, 20, 22), size=(512, 64), style="InterDisplay-BoldItalic"):
    """Lettering on a clear ground."""
    w, h = size
    im = Image.new("RGBA", (w * 2, h * 2), (*ink, 0))
    d = ImageDraw.Draw(im)
    f = font(h * 1.5, style)
    wide = d.textlength(text, font=f)
    if wide > w * 1.94:
        f = font(h * 1.5 * w * 1.94 / wide, style)
    d.text((w, h), text, font=f, fill=(*ink, 255), anchor="mm")
    return im.resize(size, Image.LANCZOS)


__all__ = [n for n in dir() if not n.startswith("_")]
