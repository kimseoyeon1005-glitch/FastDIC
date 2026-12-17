import numpy as np, cv2

TRAIN_FRACTION = 0.65  # left part of the reference micrographs used as training texture


def load_image(path):
    """Greyscale uint8/uint16 image; robust to non-ASCII paths."""
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(path)
    if im.ndim == 3:
        im = im[..., 0]
    return crop_info_bar(im)


def crop_info_bar(im):
    """Remove an SEM data bar at the bottom (rows that are mostly saturated white/black)."""
    a = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    frac = ((a > 0.94) | (a < 0.02)).mean(1)          # fraction of saturated pixels per row
    H = a.shape[0]
    bar = frac > 0.6
    lo = int(0.7 * H)                                  # a data bar never takes more than 30 %
    if not bar[-max(2, int(0.02 * H)):].any() or not bar[lo:].any():
        return im
    first = int(np.argmax(bar[lo:])) + lo
    return im[: first - 4]


def crop_mult(t, m=64):
    H, W = t.shape[-2:]
    return t[..., : H - H % m, : W - W % m]
