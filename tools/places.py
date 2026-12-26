"""Parts that only the second group of circuits needs. Same form as in venue.py: lists of parts by material."""
import numpy as np
from PIL import Image, ImageDraw

import scenery as sc
import venue as vn


def nation_flags(kind, others):
    """The strip of eight waving flags, every second one the flag of the country."""
    strip = np.asarray(vn.flags(others)(), float)
    flag = Image.new("RGB", (512, 384), (24, 40, 104))
    pen = ImageDraw.Draw(flag)
    if kind == "union":
        for wide, colour in ((76, (238, 238, 236)), (26, (200, 24, 44))):
            pen.line([(0, 0), (512, 384)], fill=colour, width=wide)
            pen.line([(0, 384), (512, 0)], fill=colour, width=wide)
        for wide, colour in ((128, (238, 238, 236)), (76, (200, 24, 44))):
            pen.rectangle([256 - wide / 2, 0, 256 + wide / 2, 384], fill=colour)
            pen.rectangle([0, 192 - wide / 2, 512, 192 + wide / 2], fill=colour)
    elif kind == "lozenge":
        pen.rectangle([0, 0, 512, 384], fill=(20, 140, 66))
        pen.polygon([(36, 192), (256, 32), (476, 192), (256, 352)], fill=(250, 216, 30))
        pen.ellipse([160, 96, 352, 288], fill=(24, 44, 116))
        pen.arc([90, 180, 420, 480], 225, 310, fill=(240, 240, 240), width=18)
    small = np.asarray(flag.resize((128, 96), Image.LANCZOS), float)
    fold = 1 + 0.16 * np.sin(np.arange(1024) / 128 * 2 * np.pi * 1.5)
    for k in range(0, 8, 2):
        strip[:, k * 128:(k + 1) * 128] = small
    strip[:, :] = np.clip(strip, 0, 255)
    for k in range(0, 8, 2):
        strip[:, k * 128:(k + 1) * 128] *= fold[None, k * 128:(k + 1) * 128, None]
    return Image.fromarray(np.uint8(np.clip(strip, 0, 255)))
