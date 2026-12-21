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

    def detect(self, rgb):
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
