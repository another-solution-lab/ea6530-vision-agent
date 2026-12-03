"""OpenCV-compatible cubic resampling for MES20 images without Python cv2."""
import numpy as np
from PIL import Image, ImageOps


def _taps(src, dst):
    # Half-pixel sampling and Keys' cubic kernel with a=-0.75 (OpenCV INTER_CUBIC).
    x = ((np.arange(dst, dtype=np.float64) + 0.5) * (src / dst) - 0.5).astype(np.float32)
    base = np.floor(x).astype(np.int32)
    phase = x - base.astype(np.float32)
    inv = 1 - phase
    a = np.float32(-0.75)
    c0 = ((a * (phase + 1) - 5 * a) * (phase + 1) + 8 * a) * (phase + 1) - 4 * a
    c1 = ((a + 2) * phase - (a + 3)) * phase * phase + 1
    c2 = ((a + 2) * inv - (a + 3)) * inv * inv + 1
    c3 = 1 - c0 - c1 - c2
    weights = np.rint(2048 * np.column_stack((c0, c1, c2, c3))).astype(np.int32)
    indexes = np.clip(base[:, None] + [-1, 0, 1, 2], 0, src - 1)
    return indexes, weights


def cubic_resize(rgb, width, height):
    src_h, src_w = rgb.shape[:2]
    if (src_w, src_h) == (width, height):
        return rgb
    xs, ax = _taps(src_w, width)
    ys, ay = _taps(src_h, height)
    result = np.zeros((height, width, 3), dtype=np.int32)
    # Compute only rows and columns needed for the 224-square model input.
    for j in range(4):
        row = np.zeros_like(result)
        for i in range(4):
            row += rgb[ys[:, j, None], xs[None, :, i]] * ax[None, :, i, None]
        result += row * ay[:, j, None, None]
    return np.clip((result + (1 << 21)) >> 22, 0, 255).astype(np.uint8)


def load_rgb(path):
    with Image.open(path) as src:
        return np.asarray(ImageOps.exif_transpose(src).convert("RGB"))
