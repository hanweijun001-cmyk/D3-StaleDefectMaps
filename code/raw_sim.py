"""RAW-domain defect simulation, PROTOCOL Amendment 10.

8-bit sRGB (BGR order, as cv2 reads it) -> linear -> RGGB Bayer -> defects on the Bayer plane
-> 16-bit bilinear demosaic -> sRGB -> 8-bit -> JPEG q95 round trip.
"""
import cv2
import numpy as np

JPEG_QUALITY = 95
FULL = 65535

_x = np.arange(256, dtype=np.float64) / 255.
_TO_LIN = np.where(_x <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype(np.float32)
_y = np.arange(FULL + 1, dtype=np.float64) / FULL
_TO_SRGB = np.round(255. * np.where(_y <= 0.0031308, 12.92 * _y,
                                    1.055 * _y ** (1 / 2.4) - 0.055)).clip(0, 255).astype(np.uint8)

# channel index (BGR) of each Bayer site, RGGB with R at (0, 0)
_SITE = ((2, 1), (1, 0))


def mosaic16(image_bgr):
    lin = _TO_LIN[image_bgr]
    bayer = np.empty(image_bgr.shape[:2], np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            bayer[dy::2, dx::2] = lin[dy::2, dx::2, _SITE[dy][dx]]
    return np.round(bayer * FULL).astype(np.uint16)


def _pick_code():
    """Find the OpenCV Bayer code that inverts mosaic16 for RGGB (self-test on flat colours)."""
    cands = {name: getattr(cv2, name) for name in
             ('COLOR_BayerBG2BGR', 'COLOR_BayerGB2BGR', 'COLOR_BayerRG2BGR', 'COLOR_BayerGR2BGR')}
    good = []
    for name, code in cands.items():
        ok = True
        for colour in ((255, 0, 0), (0, 255, 0), (0, 0, 255), (40, 120, 220)):
            img = np.zeros((16, 16, 3), np.uint8)
            img[:] = colour
            out = cv2.cvtColor(mosaic16(img), code)[4:12, 4:12]
            ref = np.round(_TO_LIN[np.array(colour, np.uint8)] * FULL)
            if np.abs(out.reshape(-1, 3).astype(np.float64) - ref).max() > 2:
                ok = False
                break
        if ok:
            good.append(name)
    if len(good) != 1:
        raise RuntimeError(f'Bayer self-test failed: {good}')
    return good[0], cands[good[0]]


CODE_NAME, CODE = _pick_code()


def raw_apply(image_bgr, mask, values):
    """Camera simulation with defects written on the Bayer plane (mask/values in sensor coordinates)."""
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[:2] != mask.shape:
        raise ValueError('Expected HxWx3 uint8 image and HxW mask')
    bayer = mosaic16(image_bgr)
    m = mask != 0
    bayer[m] = np.where(values[m] >= 128, FULL, 0).astype(np.uint16)
    rgb16 = cv2.cvtColor(bayer, CODE)
    srgb = _TO_SRGB[rgb16]
    ok, buf = cv2.imencode('.jpg', srgb, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError('JPEG encode failed')
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


_K3 = np.ones((3, 3), np.uint8)


def footprint(mask):
    """Supplied mask -> demosaic footprint (3x3 dilation)."""
    return cv2.dilate(np.ascontiguousarray(mask != 0, dtype=np.uint8), _K3)
