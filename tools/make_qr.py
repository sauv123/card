"""Portrait QR: a scannable QR code whose dots draw Sauveer's face.

How it stays scannable
- Error correction is H (30% of the code can be damaged and still read).
- Scanners read each module at its centre, so every module's centre block is always the true
  QR colour; only the outer ring of each module is free to draw the photo (halftone).
- Finder squares, timing lines, alignment and format info are drawn solid, never photo.
- A 4-module quiet zone surrounds the code.

Usage: python make_qr.py <url> <photo> <out.png> [version] [module_px] [sub] [core]
  sub  = sub-cells per module side (dither resolution), core = centre sub-cells forced to QR colour.
"""
import sys
import numpy as np
import qrcode
from PIL import Image, ImageOps, ImageDraw, ImageEnhance

INK = (14, 23, 51)        # navy
PAPER = (246, 246, 244)
ACCENT = (45, 91, 255)    # cobalt: finder centres, and the photo's dots
RF = 0.9                  # finder corner rounding, in modules (rounder looks softer but some readers dislike it)
PHOTO_INK = ACCENT
CROP = (0.17, 0.10, 0.66)  # left, top, size as fractions of photo width
GAMMA = 1.0

ALIGN = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
         7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50]}


def function_mask(v, n):
    m = np.zeros((n, n), bool)
    for r, c in [(0, 0), (0, n - 8), (n - 8, 0)]:          # finders + separators
        m[max(r, 0):r + 8, max(c, 0):c + 8] = True
    m[6, :] = True; m[:, 6] = True                           # timing
    cs = ALIGN[v]
    for r in cs:
        for c in cs:
            if (r, c) in [(6, 6), (6, cs[-1]), (cs[-1], 6)]:
                continue
            m[r - 2:r + 3, c - 2:c + 3] = True
    m[8, :9] = True; m[:9, 8] = True                         # format info
    m[8, n - 8:] = True; m[n - 8:, 8] = True
    if v >= 7:                                               # version info
        m[:6, n - 11:n - 8] = True; m[n - 11:n - 8, :6] = True
    return m


def finder_boxes(n):
    return [(0, 0), (0, n - 7), (n - 7, 0)]


def build(url, photo, out, version=8, mpx=24, sub=4, core=2, quiet=4):
    qr = qrcode.QRCode(version=version, error_correction=qrcode.constants.ERROR_CORRECT_H, border=0)
    qr.add_data(url); qr.make(fit=False)
    bits = np.array(qr.get_matrix(), bool)                   # True = dark
    n = bits.shape[0]
    fmask = function_mask(version, n)

    # photo -> dithered bitmap at sub-cell resolution
    res = n * sub
    src = Image.open(photo).convert('RGB')
    w, h = src.size
    img = src.convert('L')
    s = int(w * CROP[2])                                     # face fills the frame (hair to chin)
    left = int(w * CROP[0]); top = int(h * CROP[1])
    img = img.crop((left, top, left + s, top + s))
    import cv2                                               # local contrast so eyes, brows and mouth survive the dither
    g = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6)).apply(np.asarray(img))
    img = Image.fromarray(g).resize((res, res), Image.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=2)
    arr = np.asarray(img, float) / 255.0
    arr = arr ** GAMMA
    # the studio backdrop becomes clean paper, so only the person is drawn
    crop_rgb = np.asarray(src.crop((left, top, left + s, top + s)).resize((res, res), Image.LANCZOS), float)
    bg = (np.abs(crop_rgb - 227).max(axis=2) < 14)
    arr[bg] = 1.0
    # Floyd-Steinberg
    a = arr.copy(); dith = np.zeros_like(a, bool)
    for y in range(res):
        for x in range(res):
            old = a[y, x]; new = 1.0 if old > 0.5 else 0.0
            dith[y, x] = new == 0.0
            e = old - new
            if x + 1 < res: a[y, x + 1] += e * 7 / 16
            if y + 1 < res:
                if x > 0: a[y + 1, x - 1] += e * 3 / 16
                a[y + 1, x] += e * 5 / 16
                if x + 1 < res: a[y + 1, x + 1] += e * 1 / 16

    cell = mpx // sub
    size = (n + 2 * quiet) * mpx
    im = Image.new('RGB', (size, size), PAPER)
    px = im.load()
    lo = (sub - core) // 2
    for r in range(n):
        for c in range(n):
            if fmask[r, c]:
                continue
            for sy in range(sub):
                for sx in range(sub):
                    inner = lo <= sy < lo + core and lo <= sx < lo + core
                    dark = bits[r, c] if inner else dith[r * sub + sy, c * sub + sx]
                    if dark:
                        x0 = (c + quiet) * mpx + sx * cell; y0 = (r + quiet) * mpx + sy * cell
                        for yy in range(y0, y0 + cell):
                            for xx in range(x0, x0 + cell):
                                px[xx, yy] = INK if inner else PHOTO_INK

    d = ImageDraw.Draw(im)
    # timing / alignment / format modules: solid rounded dots
    for r in range(n):
        for c in range(n):
            in_finder = (r < 7 and c < 7) or (r < 7 and c >= n - 7) or (r >= n - 7 and c < 7)
            if fmask[r, c] and bits[r, c] and not in_finder:
                x0 = (c + quiet) * mpx; y0 = (r + quiet) * mpx
                d.rounded_rectangle([x0 + 1, y0 + 1, x0 + mpx - 2, y0 + mpx - 2], radius=mpx // 3, fill=INK)
    # finders: rounded squares with a cobalt eye
    for r, c in finder_boxes(n):
        x0 = (c + quiet) * mpx; y0 = (r + quiet) * mpx
        d.rounded_rectangle([x0, y0, x0 + 7 * mpx - 1, y0 + 7 * mpx - 1], radius=int(mpx * RF), fill=INK)
        d.rounded_rectangle([x0 + mpx, y0 + mpx, x0 + 6 * mpx - 1, y0 + 6 * mpx - 1], radius=int(mpx * RF * 0.6), fill=PAPER)
        d.rounded_rectangle([x0 + 2 * mpx, y0 + 2 * mpx, x0 + 5 * mpx - 1, y0 + 5 * mpx - 1], radius=int(mpx * RF * 0.4), fill=ACCENT)
    im.save(out)
    return out


if __name__ == '__main__':
    url, photo, out = sys.argv[1:4]
    v = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    mpx = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    sub = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    core = int(sys.argv[7]) if len(sys.argv) > 7 else 2
    print(build(url, photo, out, v, mpx, sub, core))
