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


def _binarize(gray):
    """Black and white with a local threshold, so shadows and gradients don't
    turn into black blotches; solid dark areas stay filled."""
    h, w = gray.shape[:2]
    block = max(15, (min(h, w) // 40) | 1)  # odd, about 2.5% of the page
    local = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 15)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    solid = gray < 0.6 * otsu
    bw = np.where((local == 0) | solid, 0, 255).astype(np.uint8)
    return cv2.medianBlur(bw, 3)  # remove isolated specks


def enhance(rgb, mode="auto"):
    """Flatten the lighting, whiten the paper and boost contrast.

    `mode` is one of FILTERS. Returns (image, resolved_mode): an RGB
    (H, W, 3) image for "color", greyscale (H, W) for "gray", and greyscale
    holding only 0 and 255 for "bw".
    """
    norm = _flatten_lighting(rgb)
    gray = cv2.cvtColor(norm, cv2.COLOR_RGB2GRAY)
    if mode == "auto":
        mode = "color" if is_color_document(norm) else "gray"
    black = min(110.0, float(np.percentile(gray, 1.5)))
    if mode == "color":
        return cv2.LUT(norm, _levels_lut(black, 1.15)), mode
    if mode == "bw":
        return _binarize(cv2.LUT(gray, _levels_lut(black, 1.0))), mode
    return cv2.LUT(gray, _levels_lut(black, 1.35)), "gray"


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
