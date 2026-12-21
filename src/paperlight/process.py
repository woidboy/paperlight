# SPDX-License-Identifier: GPL-3.0-or-later
"""Perspective correction and automatic enhancement of a scanned page."""

import cv2
import numpy as np

from .detect import default_detector, order_corners

MAX_PAGE_SIDE = 3508  # A4 at 300 dpi


def estimate_aspect(corners_px, image_size):
    """Estimate the real width/height ratio of a photographed rectangle.

    Zhang & He, "Whiteboard scanning and image enhancement" (2007): recovers the
    focal length from the four corners, assuming square pixels and the
    principal point at the image centre. Returns None when the estimate is
    unreliable (for example, when the page is almost parallel to the sensor).
    """
    tl, tr, br, bl = order_corners(corners_px)
    w, h = image_size
    u0, v0 = w / 2.0, h / 2.0
    m1, m2, m3, m4 = (np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br))
    den2 = np.dot(np.cross(m2, m4), m3)
    den3 = np.dot(np.cross(m3, m4), m2)
    if abs(den2) < 1e-9 or abs(den3) < 1e-9:
        return None
    k2 = np.dot(np.cross(m1, m4), m3) / den2
    k3 = np.dot(np.cross(m1, m4), m2) / den3
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    n21, n22, n23 = n2
    n31, n32, n33 = n3
    if abs(n23 * n33) < 1e-9:
        return None
    f2 = -((n21 * n31 - (n21 * n33 + n23 * n31) * u0 + n23 * n33 * u0 * u0)
           + (n22 * n32 - (n22 * n33 + n23 * n32) * v0 + n23 * n33 * v0 * v0)) / (n23 * n33)
    f = np.sqrt(f2) if f2 > 0 else 0.0
    # Plausible phone focal lengths: 0.5x .. 3x the image's longer side.
    if not (0.5 * max(w, h) < f < 3.0 * max(w, h)):
        return None
    A_inv = np.linalg.inv(np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]]))
    a2, a3 = A_inv @ n2, A_inv @ n3
    ratio = np.sqrt(np.dot(a2, a2) / np.dot(a3, a3))
    return float(ratio) if np.isfinite(ratio) and 0.2 < ratio < 5 else None


def warp(rgb, corners_px):
    """Flatten the quadrilateral `corners_px` (tl, tr, br, bl) into a rectangle."""
    tl, tr, br, bl = order_corners(corners_px)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    ratio = estimate_aspect(corners_px, (rgb.shape[1], rgb.shape[0]))
    if ratio is not None:
        # Keep the larger measured side and derive the other from the ratio.
        if width >= height * ratio:
            height = width / ratio
        else:
            width = height * ratio
    scale = min(1.0, MAX_PAGE_SIDE / max(width, height))
    W, H = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    return cv2.warpPerspective(rgb, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _background(gray):
    """Estimate the lighting on the paper: remove dark marks, then blur."""
    h, w = gray.shape[:2]
    s = 256 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    # A big max-filter erases text, lines and medium-sized blocks.
    small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    small = cv2.medianBlur(small, 15)
    small = cv2.GaussianBlur(small, (0, 0), 3)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _flatten_lighting(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = np.maximum(_background(gray), 1).astype(np.float32)
    gain = (255.0 / bg)[..., None]
    out = np.clip(rgb.astype(np.float32) * gain, 0, 255)
    # Remove a global colour cast using the brightest (paper) pixels.
    paper = out.reshape(-1, 3)[gray.reshape(-1) >= np.percentile(gray, 60)]
    if len(paper):
        white = np.maximum(np.percentile(paper, 50, axis=0), 1)
        out = np.clip(out * (white.mean() / white), 0, 255)
    return out.astype(np.uint8)


def is_color_document(rgb):
    small = cv2.resize(rgb, (256, int(256 * rgb.shape[0] / rgb.shape[1]) or 1), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    mask = val > 50
    if not mask.any():
        return False
    # Run on a lighting-normalised image so a colour cast doesn't count.
    return float((sat[mask] > 80).mean()) > 0.003


def _levels_lut(black, gamma):
    x = np.arange(256, dtype=np.float32)
    y = np.clip((x - black) / max(1.0, 255.0 - black), 0, 1) ** gamma
    return (y * 255).astype(np.uint8)


# Filters a page can use. "auto" picks colour or greyscale per page.
FILTERS = ("auto", "color", "gray", "bw")


# Black-and-white settings: darkness -1 (lighter) .. 1 (darker),
# cleanup 0 (keep every dot) .. 1 (remove larger specks).
BW_DEFAULTS = {"darkness": 0.0, "cleanup": 0.5}
# Colour and grey settings: darkness -1 (lighter) .. 1 (darker),
# strength -1 (softer, closer to the photo) .. 1 (stronger: whiter paper, more contrast).
TONE_DEFAULTS = {"darkness": 0.0, "strength": 0.0}


def binarize(gray, darkness=0.0, cleanup=0.5, upscale=True):
    """Pure black and white for documents.

    Each pixel is compared with the midpoint between the darkest and the
    lightest values around it, so letters keep their natural weight and
    faint strokes survive; shadows don't matter because only local contrast
    counts. Large dark areas (photos, filled shapes) stay black. Small pages
    are enlarged 2x first, for smoother letter edges. Isolated specks are
    removed by size, which keeps thin lines intact.

    darkness: -1 (lighter, thinner) .. 1 (darker, bolder)
    cleanup: 0 (keep every dot) .. 1 (remove larger specks)
    """
    h, w = gray.shape[:2]
    scale = 2 if upscale and max(h, w) < 2200 else 1
    g = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC) if scale > 1 else gray
    darkness = float(np.clip(darkness, -1, 1))
    win = max(9, (min(g.shape) // 40) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (win, win))
    hi = cv2.blur(cv2.dilate(g, kernel), (win, win)).astype(np.float32)
    lo = cv2.blur(cv2.erode(g, kernel), (win, win)).astype(np.float32)
    gf = g.astype(np.float32)
    frac = 0.57 + 0.18 * darkness
    # Only where there is real contrast, measured against this page's own
    # ink-to-paper range: blotchy or shaded paper stays white, while faint
    # pencil on a page without dark ink still counts.
    paper, ink = np.percentile(g[::4, ::4], (95, 1))
    min_contrast = max(30.0, 0.4 * (paper - ink)) * (1 - 0.25 * darkness)
    black = (gf < lo + frac * (hi - lo)) & ((hi - lo) > min_contrast)
    otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    black |= gf < min(0.55 * otsu, 100) * (1 + 0.3 * darkness)
    bw = np.where(black, 0, 255).astype(np.uint8)
    min_area = int(round(float(np.clip(cleanup, 0, 1)) * 10 * (max(bw.shape) / 1000.0) ** 2))
    if min_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(255 - bw, connectivity=8)
        small = np.nonzero(stats[1:, cv2.CC_STAT_AREA] < min_area)[0] + 1
        if len(small):
            lut = np.zeros(n, bool)
            lut[small] = True
            bw[lut[labels]] = 255
    return bw


def bw_source(rgb):
    """The greyscale page that black and white is computed from."""
    norm = _flatten_lighting(rgb)
    gray = cv2.cvtColor(norm, cv2.COLOR_RGB2GRAY)
    black = min(110.0, float(np.percentile(gray, 1.5)))
    return cv2.LUT(gray, _levels_lut(black, 1.35))


def _tone_lut(black, gamma, settings):
    darkness = float(np.clip(settings["darkness"], -1, 1))
    strength = float(np.clip(settings["strength"], -1, 1))
    black = min(160.0, black + 45 * max(strength, 0))
    white = 255.0 - 40 * max(strength, 0)
    gamma = gamma * (1.6 ** darkness)
    x = np.arange(256, dtype=np.float32)
    y = np.clip((x - black) / max(1.0, white - black), 0, 1) ** gamma
    return (y * 255).astype(np.uint8)


def _soften(enhanced, rgb, strength):
    """Blend towards the unprocessed photo for strength < 0."""
    if strength >= 0:
        return enhanced
    original = rgb if enhanced.ndim == 3 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    a = min(0.8, -float(strength) * 0.8)
    return cv2.addWeighted(enhanced, 1 - a, original, a, 0)


def enhance(rgb, mode="auto", bw=None, tone=None):
    """Flatten the lighting, whiten the paper and boost contrast.

    `mode` is one of FILTERS. Returns (image, resolved_mode): an RGB
    (H, W, 3) image for "color", greyscale (H, W) for "gray", and greyscale
    holding only 0 and 255 for "bw". `bw` adjusts black and white, `tone`
    adjusts colour and grey (see BW_DEFAULTS and TONE_DEFAULTS).
    """
    if mode == "bw":
        settings = dict(BW_DEFAULTS, **(bw or {}))
        return binarize(bw_source(rgb), settings["darkness"], settings["cleanup"]), "bw"
    norm = _flatten_lighting(rgb)
    gray = cv2.cvtColor(norm, cv2.COLOR_RGB2GRAY)
    if mode == "auto":
        mode = "color" if is_color_document(norm) else "gray"
    black = min(110.0, float(np.percentile(gray, 1.5)))
    settings = dict(TONE_DEFAULTS, **(tone or {}))
    if mode == "color":
        out = cv2.LUT(norm, _tone_lut(black, 1.15, settings))
    else:
        out, mode = cv2.LUT(gray, _tone_lut(black, 1.35, settings)), "gray"
    return _soften(out, rgb, settings["strength"]), mode


def find_corners(rgb, detector=None):
    """Page corners (0..1 coordinates) in a full-resolution photo, or None."""
    return (detector or default_detector()).detect(rgb, thorough=True)


def straighten(rgb, corners_norm):
    """Crop and flatten the page; without corners, keep the whole photo."""
    h, w = rgb.shape[:2]
    if corners_norm is not None:
        return warp(rgb, np.asarray(corners_norm, dtype=np.float32) * [w, h])
    s = min(1.0, MAX_PAGE_SIDE / max(w, h))
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb


def prepare_page(rgb, corners_norm=None, detector=None):
    """Crop and straighten a captured or imported image (no filter yet).

    `corners_norm` are corners in 0..1 frame coordinates (from the live
    preview). If they're missing, detection runs on the full image; if nothing
    is found, the whole image is used.
    """
    if corners_norm is None:
        corners_norm = find_corners(rgb, detector)
    return straighten(rgb, corners_norm)


def make_page(rgb, corners_norm=None, detector=None, mode="auto"):
    """Full pipeline: straighten, then filter. Returns the filtered image."""
    return enhance(prepare_page(rgb, corners_norm, detector), mode)[0]


def is_bilevel(img):
    """True for an image that holds only pure black and white."""
    return img.ndim == 2 and not np.any((img != 0) & (img != 255))


def rotate(img, clockwise=True):
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE)


def thumbnail(img, max_side=400):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return np.ascontiguousarray(img)
