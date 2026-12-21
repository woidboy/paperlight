# SPDX-License-Identifier: GPL-3.0-or-later
"""A zoomable, pannable view of a page image.

- Touch: pinch to zoom (the point between the fingers stays in place, and
  moving both fingers pans), drag with one finger to pan, double-tap to zoom
  in on a spot or back out to the whole page.
- Mouse: Ctrl + scroll wheel zooms at the pointer, drag pans, double-click
  toggles the zoom.

The page starts as a fast preview texture and switches to the full-resolution
image once it is zoomed in.
"""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gsk", "4.0")
gi.require_version("Graphene", "1.0")
from gi.repository import Gdk, Graphene, Gsk, Gtk  # noqa: E402

MAX_ZOOM = 8.0
DOUBLE_TAP_ZOOM = 2.5
FULL_RES_ABOVE = 1.3  # load the full-resolution image beyond this zoom
MARGIN = 12


class _Canvas(Gtk.Widget):
    """Draws the page at the view's current zoom, centred when it's smaller."""

    def __init__(self, view):
        super().__init__()
        self.view = view

    def do_measure(self, orientation, for_size):
        w, h = self.view.display_size()
        size = int(w if orientation == Gtk.Orientation.HORIZONTAL else h) + 2 * MARGIN
        return size, size, -1, -1

    def do_snapshot(self, snapshot):
        texture = self.view.texture
        if texture is None:
            return
        dw, dh = self.view.display_size()
        x, y = self.view.image_offset(self.get_width(), self.get_height())
        rect = Graphene.Rect().init(x, y, dw, dh)
        if hasattr(snapshot, "append_scaled_texture"):
            snapshot.append_scaled_texture(texture, Gsk.ScalingFilter.TRILINEAR, rect)
        else:
            snapshot.append_texture(texture, rect)


class ZoomView(Gtk.ScrolledWindow):
    def __init__(self):
        super().__init__(hexpand=True, vexpand=True)
        self.add_css_class("zoom-view")
        self.texture = None
        self.zoom = 1.0
        self._image_size = (1, 1)
        self._full_loader = None
        self._has_full = False
        self._viewport_size = (0, 0)
        self._pointer = (0.0, 0.0)
        self._canvas = _Canvas(self)
        self.set_child(self._canvas)

        pinch = Gtk.GestureZoom(propagation_phase=Gtk.PropagationPhase.CAPTURE)
        pinch.connect("begin", self._on_pinch_begin)
        pinch.connect("scale-changed", self._on_pinch)
        self.add_controller(pinch)

        taps = Gtk.GestureClick()
        taps.connect("pressed", self._on_pressed)
        self.add_controller(taps)

        scroll = Gtk.EventControllerScroll(flags=Gtk.EventControllerScrollFlags.VERTICAL)
        scroll.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        scroll.connect("scroll", self._on_scroll)
        self.add_controller(scroll)

        motion = Gtk.EventControllerMotion()
        motion.connect("motion", lambda c, x, y: setattr(self, "_pointer", (x, y)))
        self.add_controller(motion)

        # Touch drags already pan the scrolled window; this adds it for mice.
        pan = Gtk.GestureDrag()
        pan.connect("drag-begin", self._on_pan_begin)
        pan.connect("drag-update", self._on_pan)
        self.add_controller(pan)

    # ---- content ------------------------------------------------------------------

    def set_page(self, preview, size, full_loader, keep_zoom=False):
        """Show a page: `preview` texture, full `size` (w, h), and a function
        returning the full-resolution texture (called when zooming in)."""
        self.texture = preview
        self._image_size = size
        self._full_loader = full_loader
        self._has_full = False
        if not keep_zoom:
            self.zoom = 1.0
            self.get_hadjustment().set_value(0)
            self.get_vadjustment().set_value(0)
        elif self.zoom > FULL_RES_ABOVE:
            self._load_full()
        self._canvas.queue_resize()
        self._canvas.queue_draw()

    def _load_full(self):
        if not self._has_full and self._full_loader is not None:
            self.texture = self._full_loader()
            self._has_full = True

    # ---- geometry -------------------------------------------------------------------

    def _fit_scale(self):
        vw = max(1, self.get_width() - 2 * MARGIN)
        vh = max(1, self.get_height() - 2 * MARGIN)
        iw, ih = self._image_size
        return min(vw / iw, vh / ih)

    def display_size(self):
        iw, ih = self._image_size
        s = self._fit_scale() * self.zoom
        return iw * s, ih * s

    def image_offset(self, width, height):
        dw, dh = self.display_size()
        return max(MARGIN, (width - dw) / 2), max(MARGIN, (height - dh) / 2)

    def do_size_allocate(self, width, height, baseline):
        Gtk.ScrolledWindow.do_size_allocate(self, width, height, baseline)
        if (width, height) != self._viewport_size:
            self._viewport_size = (width, height)
            self._canvas.queue_resize()

    def _point_at(self, x, y):
        """Image point (0..1) under the view position (x, y)."""
        dw, dh = self.display_size()
        cw = max(self.get_width(), dw + 2 * MARGIN)
        ch = max(self.get_height(), dh + 2 * MARGIN)
        ox, oy = self.image_offset(cw, ch)
        u = (self.get_hadjustment().get_value() + x - ox) / dw
        v = (self.get_vadjustment().get_value() + y - oy) / dh
        return min(1.0, max(0.0, u)), min(1.0, max(0.0, v))

    def _set_zoom(self, zoom, anchor, x, y):
        """Zoom so that image point `anchor` (u, v) ends up at view position (x, y)."""
        self.zoom = min(MAX_ZOOM, max(1.0, zoom))
        if self.zoom > FULL_RES_ABOVE:
            self._load_full()
        dw, dh = self.display_size()
        vw, vh = self.get_width(), self.get_height()
        cw, ch = max(vw, dw + 2 * MARGIN), max(vh, dh + 2 * MARGIN)
        ox, oy = self.image_offset(cw, ch)
        for adj, size, view, offset, pos, frac in (
            (self.get_hadjustment(), cw, vw, ox, x, anchor[0]),
            (self.get_vadjustment(), ch, vh, oy, y, anchor[1]),
        ):
            value = min(max(0.0, frac * (dw if adj is self.get_hadjustment() else dh) + offset - pos), size - view)
            # Set the new range now, so the value isn't clamped to the old one.
            adj.configure(value, 0, size, adj.get_step_increment(), view * 0.9, view)
        self._canvas.queue_resize()
        self._canvas.queue_draw()

    # ---- input ----------------------------------------------------------------------

    def _on_pinch_begin(self, gesture, sequence):
        ok, x, y = gesture.get_bounding_box_center()
        self._pinch_start = (self.zoom, self._point_at(x, y) if ok else (0.5, 0.5))

    def _on_pinch(self, gesture, scale):
        ok, x, y = gesture.get_bounding_box_center()
        if ok:
            start_zoom, anchor = self._pinch_start
            self._set_zoom(start_zoom * scale, anchor, x, y)

    def _on_pressed(self, gesture, n_press, x, y):
        if n_press != 2:
            return
        anchor = self._point_at(x, y)
        target = 1.0 if self.zoom > 1.05 else DOUBLE_TAP_ZOOM
        self._set_zoom(target, anchor, x, y)

    def _on_scroll(self, controller, dx, dy):
        state = controller.get_current_event_state()
        if not state & Gdk.ModifierType.CONTROL_MASK:
            return False  # plain scrolling moves the page
        x, y = self._pointer
        self._set_zoom(self.zoom * (1.15 ** -dy), self._point_at(x, y), x, y)
        return True

    def _on_pan_begin(self, gesture, x, y):
        device = gesture.get_device()
        if device is not None and device.get_source() == Gdk.InputSource.TOUCHSCREEN:
            gesture.set_state(Gtk.EventSequenceState.DENIED)  # the scrolled window pans touch
            return
        self._pan_start = (self.get_hadjustment().get_value(), self.get_vadjustment().get_value())

    def _on_pan(self, gesture, dx, dy):
        if self.zoom <= 1.0:
            return
        h0, v0 = self._pan_start
        self.get_hadjustment().set_value(h0 - dx)
        self.get_vadjustment().set_value(v0 - dy)
