# SPDX-License-Identifier: GPL-3.0-or-later
"""Find the four corners of a document in a camera frame.

FairScan uses a custom segmentation model for this. This module is a classical
OpenCV detector with the same interface (an RGB frame in, four corners out), so
a model-based detector can replace it later without touching the UI.
"""

import cv2
import numpy as np

MIN_AREA_RATIO = 0.12  # the document must cover at least this part of the frame


def order_corners(pts):
    """Return corners ordered top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _angles_ok(quad, min_deg=45.0, max_deg=135.0):
    for i in range(4):
        a, b, c = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = a - b, c - b
        n = np.linalg.norm(v1) * np.linalg.norm(v2)
        if n == 0:
            return False
        ang = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0)))
        if not (min_deg <= ang <= max_deg):
            return False
    return True


class DocumentDetector:
    def __init__(self, work_size=480):
        self.work_size = work_size

    def detect(self, rgb, thorough=False):
        """Return a (4, 2) float32 array of corners normalised to 0..1, or None."""
        h, w = rgb.shape[:2]
        scale = self.work_size / max(h, w)
        if scale < 1.0:
            small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            small = rgb
        sh, sw = small.shape[:2]
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        candidates = []

        # 1. Edge map: works when the page border has some contrast.
        med = float(np.median(gray))
        edges = cv2.Canny(gray, max(10, 0.66 * med), min(255, 1.33 * med))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        candidates += self._quads(edges, cv2.RETR_LIST)

        # 2. Brightness threshold: a light page on a darker surface.
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        candidates += self._quads(th, cv2.RETR_EXTERNAL)

        min_area = MIN_AREA_RATIO * sw * sh
        best, best_area = None, 0.0
        for q in candidates:
            area = cv2.contourArea(q)
            # Ignore a quad that is just the whole frame.
            if area < min_area or area > 0.98 * sw * sh:
                continue
            q = order_corners(q)
            if not _angles_ok(q):
                continue
            if area > best_area:
                best, best_area = q, area
        if best is None:
            return None
        best[:, 0] /= sw
        best[:, 1] /= sh
        return np.clip(best, 0.0, 1.0)

    @staticmethod
    def _quads(binary, mode):
        contours, _ = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
        out = []
        for c in contours:
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    out.append(approx.reshape(4, 2).astype(np.float32))
                    break
        return out


class QuadSmoother:
    """Smooths the live outline so it doesn't jitter between frames."""

    def __init__(self, alpha=0.5, keep_frames=4):
        self.alpha = alpha
        self.keep_frames = keep_frames
        self.quad = None
        self.misses = 0

    def update(self, quad):
        if quad is None:
            self.misses += 1
            if self.misses > self.keep_frames:
                self.quad = None
            return self.quad
        self.misses = 0
        if self.quad is not None and np.abs(self.quad - quad).max() < 0.08:
            self.quad = self.alpha * quad + (1 - self.alpha) * self.quad
        else:
            self.quad = quad
        return self.quad


# ---------------------------------------------------------------------------
# Model-based detection
#
# FairScan's segmentation model (DeepLabV3+ with a MobileNet v2 encoder, by
# Pierre-Yves Nicolas, GPL-3.0, https://github.com/pynicolas/fairscan-segmentation-model)
# marks the pixels that belong to the document. The corners are then fitted
# to the outline of that area, following FairScan's approach
# (imageprocessing/DocumentDetection.kt and quad/ContourOrientation.kt):
# find the four dominant straight sides of the outline and intersect them.
# This copes with rounded, bent or partly hidden corners.

import math
import os
import threading

MODEL_SIZE = 256
_MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255  # ImageNet, as in training
_STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def find_model():
    """Path of the ONNX model, or None."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.environ.get("PAPERLIGHT_MODEL", ""),
        os.path.join(here, "..", "models", "fairscan-segmentation.onnx"),  # installed
        os.path.join(here, "..", "..", "data", "models", "fairscan-segmentation.onnx"),  # source tree
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.normpath(path)
    return None


def _angle_diff(a, b):
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(d)


def _angle_mean(a, b):
    return math.atan2(math.sin(a) + math.sin(b), math.cos(a) + math.cos(b))


def _fit_line(points):
    c = points.mean(axis=0)
    d = points - c
    xx, xy, yy = (d[:, 0] ** 2).sum(), (d[:, 0] * d[:, 1]).sum(), (d[:, 1] ** 2).sum()
    theta = 0.5 * math.atan2(2 * xy, xx - yy)
    return c, np.array([math.cos(theta), math.sin(theta)])


def _intersect(l1, l2):
    (p, d), (q, e) = l1, l2
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-9:
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return p + t * d


def quad_from_contour(contour, smooth=5, max_angle_var=math.radians(5), merge_angle=math.radians(7),
                      min_side_ratio=0.03):
    """Corners of a document from its outline, via its four dominant sides."""
    pts = np.asarray(contour, np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 20:
        return None
    # Direction of the outline at each point, smoothed over a window.
    raw = np.arctan2(np.roll(pts, -1, 0)[:, 1] - np.roll(pts, 1, 0)[:, 1],
                     np.roll(pts, -1, 0)[:, 0] - np.roll(pts, 1, 0)[:, 0])
    k = np.ones(2 * smooth + 1)
    cs = np.convolve(np.concatenate([np.cos(raw)[-smooth:], np.cos(raw), np.cos(raw)[:smooth]]), k, "valid")
    sn = np.convolve(np.concatenate([np.sin(raw)[-smooth:], np.sin(raw), np.sin(raw)[:smooth]]), k, "valid")
    angles = np.arctan2(sn, cs)
    step = np.hypot(*(np.roll(pts, -1, 0) - pts).T)
    min_len = step[:-1].sum() * min_side_ratio

    # Split the outline into runs of nearly constant direction.
    diffs = [abs((angles[(i + 1) % n] - angles[i] + math.pi) % (2 * math.pi) - math.pi) for i in range(n)]
    start_index = (int(np.argmax(diffs)) + 1) % n
    segments = []  # (start, end, angle, length)
    start, ref, length = start_index, angles[start_index], 0.0
    for s in range(1, n + 1):
        idx = (start_index + s) % n
        length += step[(idx - 1) % n]
        if s < n and _angle_diff(angles[idx], ref) < max_angle_var:
            ref = _angle_mean(ref, angles[idx])
        else:
            if length >= min_len:
                segments.append((start, idx, ref, length))
            start, ref, length = idx, angles[idx], 0.0

    # Merge neighbouring runs with the same direction.
    if len(segments) > 4:
        merged, cur = [], segments[0]
        for seg in segments[1:]:
            if _angle_diff(seg[2], cur[2]) < merge_angle:
                cur = (cur[0], seg[1], _angle_mean(cur[2], seg[2]), cur[3] + seg[3])
            else:
                merged.append(cur)
                cur = seg
        merged.append(cur)
        segments = merged

    # The four longest runs with clearly different directions are the sides.
    chosen = []
    for seg in sorted(segments, key=lambda s: -s[3]):
        if all(_angle_diff(seg[2], c[2]) >= math.radians(25) for c in chosen):
            chosen.append(seg)
            if len(chosen) == 4:
                break
    if len(chosen) != 4:
        return None
    chosen.sort(key=lambda s: s[0])
    lines = []
    for s, e, _a, _l in chosen:
        idx = np.arange(s, e) if s < e else np.concatenate([np.arange(s, n), np.arange(0, e)])
        lines.append(_fit_line(pts[idx]))
    corners = []
    for i in range(4):
        p = _intersect(lines[i], lines[(i + 1) % 4])
        if p is None:
            return None
        corners.append(p)
    return np.array(corners, np.float32)


def _refine(binary):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)


def _biggest_contour(binary):
    edges = cv2.Canny(cv2.GaussianBlur(_refine(binary), (5, 5), 0), 75, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=lambda c: abs(cv2.contourArea(c)))


def _score(quad, prob):
    """Mean probability inside the quad, favouring larger quads (as FairScan)."""
    mask = np.zeros(prob.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)
    area = mask.sum()
    if area == 0:
        return 0.0
    ratio = area / mask.size
    if ratio < 0.02:
        return 0.0
    return float((prob * mask).sum() / area) * (0.7 + 0.3 * ratio)


class SegmentationDetector:
    """Document corners from FairScan's segmentation model (run with OpenCV)."""

    def __init__(self, model_path):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self._lock = threading.Lock()  # one inference at a time

    def probabilities(self, rgb):
        """Per-pixel document probability, MODEL_SIZE x MODEL_SIZE float32."""
        img = cv2.resize(rgb, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
        blob = ((img - _MEAN) / _STD).transpose(2, 0, 1)[None]
        with self._lock:
            self.net.setInput(np.ascontiguousarray(blob))
            logits = self.net.forward()[0, 0]
        return 1.0 / (1.0 + np.exp(-logits))

    def detect(self, rgb, thorough=False):
        """Corners (normalised 0..1, tl/tr/br/bl) or None.

        `thorough` tries several thresholds and a rectangle fallback, for
        captures and imports; the live preview uses the quick path.
        """
        h, w = rgb.shape[:2]
        prob = self.probabilities(rgb)
        sx, sy = w / MODEL_SIZE, h / MODEL_SIZE
        thresholds = (0.5, 0.6, 0.7) if thorough else (0.5,)
        smooth = cv2.GaussianBlur((prob * 255).astype(np.uint8), (3, 3), 0)
        best, best_score = None, 0.0
        for t in thresholds:
            binary = np.where(smooth >= t * 255, 255, 0).astype(np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            contour = _biggest_contour(binary)
            if contour is None:
                continue
            # Fit in the photo's proportions so angles are right, then come back.
            scaled = contour.reshape(-1, 2).astype(np.float64) * [sx, sy]
            quad = quad_from_contour(scaled)
            if quad is None:
                continue
            quad = quad / [sx, sy]
            score = _score(quad, prob)
            if score > best_score:
                best, best_score = quad, score
        if best is None and thorough:
            contour = _biggest_contour(np.where(prob >= 0.5, 255, 0).astype(np.uint8))
            if contour is not None and abs(cv2.contourArea(contour)) > 0.05 * MODEL_SIZE ** 2:
                best = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)
        if best is None:
            return None
        # A little outside the frame is fine (the page edge is just cut off).
        if np.any(best < -0.02 * MODEL_SIZE) or np.any(best > 1.02 * MODEL_SIZE):
            return None
        corners = order_corners(np.clip(best / MODEL_SIZE, 0.0, 1.0))
        if cv2.contourArea((corners * [w, h]).astype(np.float32)) < MIN_AREA_RATIO * w * h * 0.5:
            return None
        return corners


def default_detector():
    """The model-based detector when the model is available, else the classic one."""
    path = find_model()
    if path:
        try:
            return SegmentationDetector(path)
        except cv2.error as e:
            print(f"Couldn't load the detection model ({e}); using edge detection")
    return DocumentDetector()
