# SPDX-License-Identifier: GPL-3.0-or-later
"""A widget for moving the four page corners by hand."""

import math

import cairo
import gi
import numpy as np

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk  # noqa: E402

MARGIN = 28  # room around the photo so corners at its edge can be grabbed
HANDLE_RADIUS = 11
HIT_RADIUS = 56  # generous, for fingers
LOUPE_RADIUS = 64
LOUPE_ZOOM = 2.5

FULL = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)


def is_convex(quad):
    """True if the four corners (in order) form a convex quadrilateral."""
    signs = []
    for i in range(4):
        a, b, c = quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(cross > 0)
    return all(signs) or not any(signs)


def _surface_from_rgb(rgb):
    h, w = rgb.shape[:2]
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_RGB24, w)
    buf = np.zeros((h, stride // 4, 4), np.uint8)
    buf[:, :w, 0] = rgb[..., 2]  # cairo RGB24 is BGRx in memory (little endian)
    buf[:, :w, 1] = rgb[..., 1]
    buf[:, :w, 2] = rgb[..., 0]
    surface = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_RGB24, w, h, stride)
    return surface, buf  # keep buf alive as long as the surface


class CornerEditor(Gtk.DrawingArea):
    def __init__(self):
        super().__init__(hexpand=True, vexpand=True)
        self.set_draw_func(self._draw)
        self._surface = None
        self._pixels = None
        self._size = (1, 1)
        self.corners = FULL.copy()
        self._active = -1
        self._drag_origin = None
        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._on_begin)
        drag.connect("drag-update", self._on_update)
        drag.connect("drag-end", self._on_end)
        self.add_controller(drag)

    def set_image(self, rgb, corners):
        self._surface, self._pixels = _surface_from_rgb(np.ascontiguousarray(rgb))
        self._size = (rgb.shape[1], rgb.shape[0])
        self.set_corners(corners)

    def set_corners(self, corners):
        self.corners = (FULL if corners is None else np.asarray(corners, dtype=np.float32)).copy()
        self.queue_draw()

    # ---- geometry -------------------------------------------------------------

    def _layout(self):
        w, h = self.get_width(), self.get_height()
        iw, ih = self._size
        scale = max(1e-3, min((w - 2 * MARGIN) / iw, (h - 2 * MARGIN) / ih))
        ox, oy = (w - iw * scale) / 2, (h - ih * scale) / 2
        return scale, ox, oy

    def _to_widget(self, pt):
        scale, ox, oy = self._layout()
        return ox + pt[0] * self._size[0] * scale, oy + pt[1] * self._size[1] * scale

    def _to_norm(self, x, y):
        scale, ox, oy = self._layout()
        return (min(1.0, max(0.0, (x - ox) / (self._size[0] * scale))),
                min(1.0, max(0.0, (y - oy) / (self._size[1] * scale))))

    # ---- dragging ---------------------------------------------------------------

    def _on_begin(self, gesture, x, y):
        best, best_d = -1, HIT_RADIUS
        for i, c in enumerate(self.corners):
            cx, cy = self._to_widget(c)
            d = math.hypot(cx - x, cy - y)
            if d < best_d:
                best, best_d = i, d
        if best < 0:
            gesture.set_state(Gtk.EventSequenceState.DENIED)
            return
        # Claim the touch so nothing else (scrolling, swipe back) takes it.
        gesture.set_state(Gtk.EventSequenceState.CLAIMED)
        self._active = best
        # Move relative to where the finger landed, so the handle doesn't jump.
        self._drag_origin = (self._to_widget(self.corners[best]), (x, y))
        self.queue_draw()

    def _on_update(self, gesture, dx, dy):
        if self._active < 0:
            return
        (cx, cy), _start = self._drag_origin
        self.corners[self._active] = self._to_norm(cx + dx, cy + dy)
        self.queue_draw()

    def _on_end(self, gesture, dx, dy):
        self._active = -1
        self.queue_draw()

    # ---- drawing ------------------------------------------------------------------

    def _accent(self):
        sm = Adw.StyleManager.get_default()
        if hasattr(sm, "get_accent_color_rgba"):
            c = sm.get_accent_color_rgba()
            return c.red, c.green, c.blue
        return 0.21, 0.52, 0.89

    def _draw(self, area, cr, width, height):
        if self._surface is None:
            return
        scale, ox, oy = self._layout()
        iw, ih = self._size
        cr.save()
        cr.translate(ox, oy)
        cr.scale(scale, scale)
        cr.set_source_surface(self._surface, 0, 0)
        cr.get_source().set_filter(cairo.FILTER_GOOD)
        cr.paint()
        cr.restore()

        pts = [self._to_widget(c) for c in self.corners]
        r, g, b = self._accent()
        # Dim everything outside the page.
        cr.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        cr.rectangle(ox, oy, iw * scale, ih * scale)
        cr.move_to(*pts[0])
        for p in pts[1:]:
            cr.line_to(*p)
        cr.close_path()
        cr.set_source_rgba(0, 0, 0, 0.45)
        cr.fill()
        cr.set_fill_rule(cairo.FILL_RULE_WINDING)

        ok = is_convex(self.corners)
        cr.move_to(*pts[0])
        for p in pts[1:]:
            cr.line_to(*p)
        cr.close_path()
        cr.set_line_width(2.5)
        cr.set_source_rgb(*((r, g, b) if ok else (0.88, 0.11, 0.14)))
        cr.stroke()

        for i, (x, y) in enumerate(pts):
            rad = HANDLE_RADIUS * (1.35 if i == self._active else 1.0)
            cr.arc(x, y, rad, 0, 2 * math.pi)
            cr.set_source_rgba(1, 1, 1, 0.9)
            cr.fill_preserve()
            cr.set_line_width(3)
            cr.set_source_rgb(r, g, b)
            cr.stroke()

        if self._active >= 0:
            self._draw_loupe(cr, width, pts[self._active], scale, ox, oy)

    def _draw_loupe(self, cr, width, point, scale, ox, oy):
        """Magnified view of the corner being moved, away from the finger."""
        x, y = point
        lx = width - LOUPE_RADIUS - 12 if x < width / 2 else LOUPE_RADIUS + 12
        ly = LOUPE_RADIUS + 12
        cr.save()
        cr.arc(lx, ly, LOUPE_RADIUS, 0, 2 * math.pi)
        cr.clip()
        cr.set_source_rgb(0, 0, 0)
        cr.paint()
        z = scale * LOUPE_ZOOM
        cr.translate(lx - (x - ox) * LOUPE_ZOOM, ly - (y - oy) * LOUPE_ZOOM)
        cr.scale(z, z)
        cr.set_source_surface(self._surface, 0, 0)
        cr.get_source().set_filter(cairo.FILTER_GOOD)
        cr.paint()
        cr.restore()
        # Crosshair and border.
        r, g, b = self._accent()
        cr.set_source_rgb(r, g, b)
        cr.set_line_width(1.5)
        for dx, dy in ((-10, 0), (10, 0), (0, -10), (0, 10)):
            cr.move_to(lx + dx * 0.3, ly + dy * 0.3)
            cr.line_to(lx + dx, ly + dy)
        cr.stroke()
        cr.arc(lx, ly, LOUPE_RADIUS, 0, 2 * math.pi)
        cr.set_source_rgba(1, 1, 1, 0.9)
        cr.set_line_width(3)
        cr.stroke()
