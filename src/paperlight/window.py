# SPDX-License-Identifier: GPL-3.0-or-later

import json
import os
import threading
import time
from gettext import gettext as _

import cv2
import gi
import numpy as np

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Graphene", "1.0")
from gi.repository import Adw, Gdk, Gio, GLib, Graphene, Gtk  # noqa: E402

from . import ocr, pdf, process  # noqa: E402
from .camera import Camera  # noqa: E402
from .cropeditor import CornerEditor, is_convex  # noqa: E402
from .zoomview import ZoomView  # noqa: E402

MAX_ORIGINAL_SIDE = 4000  # originals kept for corner adjustment
KEEP = object()  # "leave the corners as they are"
GHOST_W, GHOST_H = 96, 128  # size of the page that follows the finger while reordering


def _encode(rgb, quality):
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpeg.tobytes()


def _decode(data):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

CONFIG_PATH = os.path.join(GLib.get_user_config_dir(), "paperlight", "config.json")


def load_config():
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_config(cfg):
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f)


def texture_from_array(img):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    return Gdk.MemoryTexture.new(w, h, Gdk.MemoryFormat.R8G8B8, GLib.Bytes.new(img.tobytes()), w * 3)


def make_spinner():
    return Adw.Spinner() if hasattr(Adw, "Spinner") else Gtk.Spinner(spinning=True)


FILTER_LABELS = {"auto": _("Auto"), "color": _("Color"), "gray": _("Gray"), "bw": _("B&W")}


class Page:
    """A scanned page: the original photo, its corners, and the filtered result.

    The original photo and the straightened page are kept as high-quality
    JPEGs, so corners and filter can be changed later without using lots of
    memory.
    """

    def __init__(self, original, corners, mode, bw=None, tone=None):
        h, w = original.shape[:2]
        s = MAX_ORIGINAL_SIDE / max(h, w)
        if s < 1:
            original = cv2.resize(original, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self._original_jpeg = _encode(original, 92)
        self.corners = None if corners is None else np.asarray(corners, dtype=np.float32)
        self.turns = 0  # quarter turns clockwise
        self.mode = mode
        self.bw = dict(process.BW_DEFAULTS, **(bw or {}))  # black-and-white settings
        self.tone = dict(process.TONE_DEFAULTS, **(tone or {}))  # colour and grey settings
        self.generation = 0  # bumped on every slider change
        self.busy = False
        self.image = self.resolved = self.thumb = None
        self._warped_jpeg = None
        self._preview_source = None

    # The methods below that do image work run in worker threads.

    def original(self):
        return _decode(self._original_jpeg)

    def build(self, corners=KEEP, mode=None):
        """Straighten and filter. `corners` = None means the whole photo.

        Returns (image, resolved, warped_jpeg).
        """
        if corners is not KEEP or self._warped_jpeg is None:
            use = self.corners if corners is KEEP else corners
            warped = process.straighten(self.original(), use)
            warped_jpeg = _encode(warped, 95)
            self._preview_source = None
        else:
            warped = _decode(self._warped_jpeg)
            warped_jpeg = self._warped_jpeg
        for _i in range(self.turns % 4):
            warped = process.rotate(warped)
        image, resolved = process.enhance(warped, mode or self.mode, bw=self.bw, tone=self.tone)
        return image, resolved, warped_jpeg

    def settings(self, mode=None):
        """The slider settings that apply to `mode` (default: the page's filter)."""
        return self.bw if (mode or self.mode) == "bw" else self.tone

    def preview_source(self):
        """The straightened page, reduced, for quick slider previews (cached)."""
        if self._preview_source is None:
            warped = _decode(self._warped_jpeg) if self._warped_jpeg else process.straighten(self.original(), self.corners)
            for _i in range(self.turns % 4):
                warped = process.rotate(warped)
            h, w = warped.shape[:2]
            s = min(1.0, 1400 / max(h, w))
            self._preview_source = cv2.resize(warped, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        return self._preview_source

    # Main thread.

    def set_result(self, image, resolved, warped_jpeg=None):
        self.image = image
        self.resolved = resolved
        if warped_jpeg is not None:
            self._warped_jpeg = warped_jpeg
        self.thumb = texture_from_array(process.thumbnail(image))

    def rotate(self):
        self._preview_source = None
        self.turns = (self.turns + 1) % 4
        self.set_result(process.rotate(self.image), self.resolved)


class PaperlightWindow(Adw.ApplicationWindow):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_default_size(360, 740)
        self.set_size_request(320, 480)
        self.set_title(_("Paperlight"))
        self.pages = []
        self.processing = 0
        self.config = load_config()
        self.camera = Camera()
        self.camera.connect("devices-changed", self._on_devices_changed)
        self.camera.connect("frame", self._on_frame)
        self.camera.connect("error", self._on_camera_error)
        self._preview_size = None
        self._quad = None

        self.toasts = Adw.ToastOverlay()
        self.nav = Adw.NavigationView()
        self.toasts.set_child(self.nav)
        self.set_content(self.toasts)

        self.nav.add(self._build_camera_page())
        self.doc_page = self._build_document_page()
        self.page_view = self._build_page_view()
        self.current_page = None
        self.nav.connect("pushed", self._on_nav_changed)
        self.nav.connect("popped", self._on_nav_changed)

        self._install_actions()
        self.connect("close-request", self._on_close)
        GLib.idle_add(self._start_camera)

    # ---- UI construction ----------------------------------------------------

    def _build_camera_page(self):
        view = Adw.ToolbarView()
        header = Adw.HeaderBar()
        self.switch_btn = Gtk.Button(icon_name="camera-switch-symbolic", tooltip_text=_("Switch Camera"))
        self.switch_btn.set_action_name("win.switch-camera")
        self.switch_btn.set_visible(False)
        header.pack_start(self.switch_btn)
        rotate_btn = Gtk.Button(icon_name="paperlight-rotate-right-symbolic", action_name="win.rotate-camera",
                                tooltip_text=_("Rotate Camera View"))
        header.pack_start(rotate_btn)

        menu = Gio.Menu()
        section = Gio.Menu()
        section.append(_("Import Image…"), "win.import")
        section.append(_("Preferences"), "win.preferences")
        menu.append_section(None, section)
        filters = Gio.Menu()
        for key in process.FILTERS:
            filters.append(FILTER_LABELS[key], f"win.default-filter::{key}")
        menu.append_section(_("Filter for New Pages"), filters)
        about = Gio.Menu()
        about.append(_("About Paperlight"), "app.about")
        menu.append_section(None, about)
        header.pack_end(Gtk.MenuButton(icon_name="open-menu-symbolic", menu_model=menu, tooltip_text=_("Main Menu"),
                                       primary=True))
        view.add_top_bar(header)

        overlay = Gtk.Overlay()
        overlay.add_css_class("camera-view")
        self.preview = Gtk.Picture(content_fit=Gtk.ContentFit.CONTAIN, can_shrink=True, hexpand=True, vexpand=True)
        overlay.set_child(self.preview)
        self.outline = Gtk.DrawingArea(can_target=False)
        self.outline.set_draw_func(self._draw_outline)
        overlay.add_overlay(self.outline)

        self.flash = Gtk.Box(can_target=False, opacity=0)
        self.flash.add_css_class("flash")
        overlay.add_overlay(self.flash)

        self.camera_status = Adw.StatusPage(icon_name="camera-disabled-symbolic", title=_("No Camera"),
                                            visible=False)
        self.camera_status.add_css_class("compact")
        self.camera_status.add_css_class("camera-status")
        status_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, halign=Gtk.Align.CENTER)
        retry_btn = Gtk.Button(label=_("Try Again"))
        retry_btn.add_css_class("pill")
        retry_btn.add_css_class("suggested-action")
        retry_btn.connect("clicked", lambda *args: self._retry_camera())
        import_btn = Gtk.Button(label=_("Import Image"), action_name="win.import")
        import_btn.add_css_class("pill")
        status_box.append(retry_btn)
        status_box.append(import_btn)
        self.camera_status.set_child(status_box)
        overlay.add_overlay(self.camera_status)
        view.set_content(overlay)

        # Bottom controls: last page thumbnail, shutter, done.
        bar = Gtk.CenterBox(margin_top=12, margin_bottom=18, margin_start=18, margin_end=18)
        bar.add_css_class("camera-controls")

        thumb_overlay = Gtk.Overlay()
        self.thumb_picture = Gtk.Image(pixel_size=52)
        thumb_frame = Gtk.Box(width_request=56, height_request=56, overflow=Gtk.Overflow.HIDDEN,
                              halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER)
        thumb_frame.add_css_class("page-thumb")
        thumb_frame.append(self.thumb_picture)
        thumb_overlay.set_child(thumb_frame)
        self.thumb_badge = Gtk.Label(halign=Gtk.Align.END, valign=Gtk.Align.START, visible=False)
        self.thumb_badge.add_css_class("badge")
        thumb_overlay.add_overlay(self.thumb_badge)
        self.thumb_spinner = make_spinner()
        self.thumb_spinner.set_visible(False)
        self.thumb_spinner.set_halign(Gtk.Align.CENTER)
        self.thumb_spinner.set_valign(Gtk.Align.CENTER)
        thumb_overlay.add_overlay(self.thumb_spinner)
        self.thumb_btn = Gtk.Button(child=thumb_overlay, tooltip_text=_("Review Pages"), sensitive=False,
                                    valign=Gtk.Align.CENTER, halign=Gtk.Align.START)
        self.thumb_btn.add_css_class("flat")
        self.thumb_btn.add_css_class("thumb-button")
        self.thumb_btn.connect("clicked", lambda *args: self.show_document())
        bar.set_start_widget(self.thumb_btn)

        self.shutter = Gtk.Button(tooltip_text=_("Capture Page"), halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER,
                                  child=Gtk.Box(css_classes=["shutter-inner"], can_target=False))
        self.shutter.add_css_class("shutter")
        self.shutter.update_property([Gtk.AccessibleProperty.LABEL], [_("Capture Page")])
        self.shutter.set_action_name("win.capture")
        bar.set_center_widget(self.shutter)

        self.done_btn = Gtk.Button(label=_("Done"), sensitive=False, valign=Gtk.Align.CENTER)
        self.done_btn.add_css_class("pill")
        self.done_btn.connect("clicked", lambda *args: self.show_document())
        bar.set_end_widget(self.done_btn)
        view.add_bottom_bar(bar)

        page = Adw.NavigationPage(title=_("Scan"), tag="camera", child=view)
        return page

    def _build_document_page(self):
        view = Adw.ToolbarView()
        header = Adw.HeaderBar()
        new_btn = Gtk.Button(icon_name="user-trash-symbolic", tooltip_text=_("Discard Document"),
                             action_name="win.discard")
        header.pack_end(new_btn)
        view.add_top_bar(header)

        self.flow = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, homogeneous=True,
                                min_children_per_line=2, max_children_per_line=4,
                                column_spacing=12, row_spacing=12,
                                margin_top=12, margin_bottom=12, margin_start=12, margin_end=12,
                                valign=Gtk.Align.START)
        scroller = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER, vexpand=True)
        scroller.set_child(self.flow)
        self.doc_scroller = scroller
        # A layer above the list for the page being dragged.
        overlay = Gtk.Overlay(child=scroller)
        self.drag_layer = Gtk.Fixed(can_target=False)
        overlay.add_overlay(self.drag_layer)
        self.drag_ghost = Gtk.Picture(content_fit=Gtk.ContentFit.CONTAIN, can_shrink=True,
                                      width_request=GHOST_W, height_request=GHOST_H, visible=False)
        self.drag_ghost.add_css_class("drag-ghost")
        self.drag_layer.put(self.drag_ghost, 0, 0)
        self._cards = []
        self._reorder = None
        self.doc_stack = Gtk.Stack()
        self.doc_stack.add_named(overlay, "pages")
        empty = Adw.StatusPage(icon_name="scanner-symbolic", title=_("No Pages"),
                               description=_("Captured pages will show up here"))
        self.doc_stack.add_named(empty, "empty")
        view.set_content(self.doc_stack)

        bar = Gtk.Box(spacing=12, homogeneous=True, margin_top=12, margin_bottom=18, margin_start=18, margin_end=18)
        add_btn = Gtk.Button(label=_("Add Page"))
        add_btn.add_css_class("pill")
        add_btn.connect("clicked", lambda *args: self.nav.pop())
        self.save_btn = Gtk.Button(label=_("Save PDF"), action_name="win.save-pdf")
        self.save_btn.add_css_class("pill")
        self.save_btn.add_css_class("suggested-action")
        bar.append(add_btn)
        bar.append(self.save_btn)
        view.add_bottom_bar(bar)
        return Adw.NavigationPage(title=_("Document"), tag="document", child=view)

    def _install_actions(self):
        for name, cb in (
            ("capture", self.on_capture),
            ("import", self.on_import),
            ("rotate-camera", self.on_rotate_camera),
            ("switch-camera", self.on_switch_camera),
            ("save-pdf", self.on_save_pdf),
            ("discard", self.on_discard),
            ("preferences", self.on_preferences),
        ):
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", cb)
            self.add_action(action)
        default = self.config.get("filter", "auto")
        self.default_filter = default if default in process.FILTERS else "auto"
        action = Gio.SimpleAction.new_stateful("default-filter", GLib.VariantType.new("s"),
                                               GLib.Variant("s", self.default_filter))
        action.connect("change-state", self.on_default_filter)
        self.add_action(action)
        self.get_application().set_accels_for_action("win.capture", ["space", "Return"])
        self.get_application().set_accels_for_action("win.import", ["<Ctrl>o"])
        self.get_application().set_accels_for_action("win.save-pdf", ["<Ctrl>s"])
        self.get_application().set_accels_for_action("win.preferences", ["<Ctrl>comma"])
        move = Gio.SimpleAction.new("move-page", GLib.VariantType.new("s"))
        move.connect("activate", lambda action, value: self._move_page(self.current_page, value.get_string()))
        self.add_action(move)
        self.ocr_languages_available = ocr.available_languages()

    # ---- camera ---------------------------------------------------------------

    def _apply_saved_rotation(self):
        cam = self.camera.current
        if cam is not None:
            self.camera.user_rotation = int(self.config.get("rotation_offset", {}).get(cam.display_name, 0)) % 360

    def _on_devices_changed(self, camera):
        self.switch_btn.set_visible(len(camera.devices) > 1)
        self._apply_saved_rotation()

    def _start_camera(self):
        if self.nav.get_visible_page().get_tag() == "camera":
            self.camera.start()
        return GLib.SOURCE_REMOVE

    def _on_frame(self, camera):
        frame, quad = camera.get_preview()
        if frame is None:
            return
        self.camera_status.set_visible(False)
        self.preview.set_paintable(texture_from_array(frame))
        self._preview_size = (frame.shape[1], frame.shape[0])
        self._quad = quad
        self.outline.queue_draw()

    def _retry_camera(self):
        self.camera_status.set_visible(False)
        self.camera.retry()

    def _on_camera_error(self, camera, message):
        self.camera_status.set_description(message + "\n" + _("You can still import images"))
        self.camera_status.set_visible(True)
        self.preview.set_paintable(None)
        self._quad = None
        self.outline.queue_draw()

    def _draw_outline(self, area, cr, width, height):
        if self._quad is None or self._preview_size is None:
            return
        iw, ih = self._preview_size
        scale = min(width / iw, height / ih)
        ox, oy = (width - iw * scale) / 2, (height - ih * scale) / 2
        pts = [(ox + x * iw * scale, oy + y * ih * scale) for x, y in self._quad]
        sm = Adw.StyleManager.get_default()
        if hasattr(sm, "get_accent_color_rgba"):
            c = sm.get_accent_color_rgba()
            r, g, b = c.red, c.green, c.blue
        else:
            r, g, b = 0.21, 0.52, 0.89
        cr.move_to(*pts[0])
        for p in pts[1:]:
            cr.line_to(*p)
        cr.close_path()
        cr.set_source_rgba(r, g, b, 0.22)
        cr.fill_preserve()
        cr.set_source_rgba(r, g, b, 0.95)
        cr.set_line_width(3)
        cr.set_line_join(1)  # round
        cr.stroke()

    def _on_nav_changed(self, *args):
        if self.nav.get_visible_page().get_tag() == "camera":
            self.camera.start()
        else:
            self.camera.stop()

    def _on_close(self, *args):
        self.camera.stop()
        return False

    # ---- actions --------------------------------------------------------------

    def on_capture(self, *args):
        frame, quad = self.camera.capture()
        if frame is None:
            self.toast(_("The camera isn't ready"))
            return
        self._flash()
        self._process_async(frame, quad)

    def _flash(self):
        self.flash.set_opacity(0.8)
        target = Adw.CallbackAnimationTarget.new(lambda v: self.flash.set_opacity(v))
        Adw.TimedAnimation.new(self.flash, 0.8, 0.0, 250, target).play()

    def _process_async(self, rgb, quad):
        self.processing += 1
        self._update_controls()
        mode = self.default_filter
        detector = self.camera.detector
        bw = dict(self.config.get("bw", {}))
        tone = dict(self.config.get("tone", {}))

        def work():
            try:
                # A thorough detection on the full photo; the live outline is
                # the fallback (it may lag behind a moving camera).
                corners = process.find_corners(rgb, detector)
                if corners is None:
                    corners = quad
                page = Page(rgb, corners, mode, bw=bw, tone=tone)
                result = page.build()
                err = None
            except Exception as e:  # keep the UI alive if OpenCV fails
                page, result, err = None, None, str(e)
            GLib.idle_add(self._page_ready, page, result, err)

        threading.Thread(target=work, daemon=True).start()

    def _page_ready(self, page, result, err):
        self.processing -= 1
        if page is None:
            self.toast(_("Couldn't process the page: {}").format(err))
        else:
            page.set_result(*result)
            self.pages.append(page)
            self._refresh_pages()
            if page.corners is None:
                toast = Adw.Toast(title=_("No page edges found"), button_label=_("Adjust"), timeout=6)
                toast.connect("button-clicked", lambda *args: self.open_corner_editor(page))
                self.toasts.add_toast(toast)
        self._update_controls()
        return GLib.SOURCE_REMOVE

    def on_import(self, *args):
        dialog = Gtk.FileDialog(title=_("Import Images"))
        filt = Gtk.FileFilter(name=_("Images"))
        filt.add_mime_type("image/jpeg")
        filt.add_mime_type("image/png")
        filt.add_mime_type("image/webp")
        filt.add_mime_type("image/tiff")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(filt)
        dialog.set_filters(filters)

        def done(dlg, res):
            try:
                files = dlg.open_multiple_finish(res)
            except GLib.Error:
                return
            for i in range(files.get_n_items()):
                self._import_file(files.get_item(i))

        dialog.open_multiple(self, None, done)

    def _import_file(self, gfile):
        def loaded(f, res):
            try:
                ok, data, _etag = f.load_contents_finish(res)
            except GLib.Error as e:
                self.toast(e.message)
                return
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                self.toast(_("Couldn't read {}").format(f.get_basename()))
                return
            self._process_async(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), None)

        gfile.load_contents_async(None, loaded)

    def on_switch_camera(self, *args):
        self.camera.switch()
        self._apply_saved_rotation()

    def on_rotate_camera(self, *args):
        cam = self.camera.current
        if cam is None:
            return
        self.camera.user_rotation = (self.camera.user_rotation + 90) % 360
        self.config.setdefault("rotation_offset", {})[cam.display_name] = self.camera.user_rotation
        save_config(self.config)

    def on_default_filter(self, action, value):
        action.set_state(value)
        self.default_filter = value.get_string()
        self.config["filter"] = self.default_filter
        save_config(self.config)

    def on_save_pdf(self, *args):
        if not self.pages:
            return
        name = time.strftime(_("Scan %Y-%m-%d %H.%M.%S")) + ".pdf"
        dialog = Gtk.FileDialog(title=_("Save PDF"), initial_name=name)
        docs = GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_DOCUMENTS)
        if docs and os.path.isdir(docs):
            dialog.set_initial_folder(Gio.File.new_for_path(docs))

        def done(dlg, res):
            try:
                gfile = dlg.save_finish(res)
            except GLib.Error:
                return
            self._write_pdf(gfile)

        dialog.save(self, None, done)

    def _ocr_settings(self):
        """(enabled, languages) for text recognition."""
        available = self.ocr_languages_available
        if not available:
            return False, []
        langs = [lang for lang in self.config.get("ocr_languages", []) if lang in available]
        return bool(self.config.get("ocr", True)), langs or ocr.default_languages(available)

    def _write_pdf(self, gfile):
        images = [p.image for p in self.pages]
        title = os.path.splitext(gfile.get_basename() or "Scan")[0]
        use_ocr, langs = self._ocr_settings()
        self.save_btn.set_sensitive(False)
        self._saving = True

        def progress(i):
            self.save_btn.set_label(_("Reading Text {}/{}…").format(i, len(images)))
            return GLib.SOURCE_REMOVE

        def work():
            layers, ocr_error = None, None
            if use_ocr:
                layers = []
                for i, img in enumerate(images, 1):
                    GLib.idle_add(progress, i)
                    try:
                        layers.append(ocr.text_layer(img, langs))
                    except Exception as e:  # save the scan anyway, just without text
                        layers.append(None)
                        ocr_error = str(e)
            try:
                data = pdf.write_pdf(images, title=title, text_layers=layers)
                gfile.replace_contents(data, None, False, Gio.FileCreateFlags.REPLACE_DESTINATION, None)
                err = None
            except Exception as e:
                err = str(e)
            GLib.idle_add(finished, err, ocr_error)

        def finished(err, ocr_error):
            self._saving = False
            self.save_btn.set_label(_("Save PDF"))
            self._update_controls()
            if err:
                self.toast(_("Couldn't save the PDF: {}").format(err))
                return
            if ocr_error:
                self.toast(_("Saved, but text recognition failed: {}").format(ocr_error))
            self._show_saved_dialog(gfile)

        threading.Thread(target=work, daemon=True).start()

    def _show_saved_dialog(self, gfile):
        dialog = Adw.AlertDialog(heading=_("PDF Saved"), body=gfile.get_basename() or "")
        dialog.add_response("open", _("Open"))
        dialog.add_response("folder", _("Show in Folder"))
        dialog.add_response("new", _("New Document"))
        dialog.add_response("close", _("Done"))
        dialog.set_response_appearance("open", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("open")
        dialog.set_close_response("close")

        def response(dlg, resp):
            launcher = Gtk.FileLauncher(file=gfile)
            if resp == "open":
                launcher.launch(self, None, None)
            elif resp == "folder":
                launcher.open_containing_folder(self, None, None)
            elif resp == "new":
                self._clear_document()

        dialog.connect("response", response)
        dialog.present(self)

    def _clear_document(self):
        self.pages.clear()
        self._refresh_pages()
        self._update_controls()
        self.nav.pop_to_tag("camera")

    # ---- preferences --------------------------------------------------------------

    def on_preferences(self, *args):
        dialog = Adw.PreferencesDialog(title=_("Preferences"))
        page = Adw.PreferencesPage()
        dialog.add(page)
        group = Adw.PreferencesGroup(title=_("Text Recognition"),
                                     description=_("Makes saved PDFs searchable and lets you copy their "
                                                   "text. Runs on this device; it takes a few seconds "
                                                   "per page."))
        page.add(group)
        available = self.ocr_languages_available
        enabled, langs = self._ocr_settings()
        switch = Adw.SwitchRow(title=_("Recognize Text"), active=enabled, sensitive=bool(available))
        if not available:
            switch.set_subtitle(_(ocr.problem or "Text recognition isn't available"))
        group.add(switch)

        lang_group = Adw.PreferencesGroup(title=_("Languages"),
                                          description=_("Choose the languages of your documents. "
                                                        "Fewer languages are faster and more accurate."))
        page.add(lang_group)
        rows = {}
        for lang in available:
            row = Adw.SwitchRow(title=_(ocr.LANGUAGE_NAMES.get(lang, lang)), active=lang in langs)
            rows[lang] = row
            lang_group.add(row)
        lang_group.set_sensitive(enabled)

        def store(*args):
            chosen = [lang for lang, row in rows.items() if row.get_active()]
            if not chosen and rows:
                # Keep at least one language.
                first = next(iter(rows))
                rows[first].set_active(True)
                return
            self.config["ocr"] = switch.get_active()
            self.config["ocr_languages"] = chosen
            lang_group.set_sensitive(switch.get_active())
            save_config(self.config)

        switch.connect("notify::active", store)
        for row in rows.values():
            row.connect("notify::active", store)
        dialog.present(self)

    def on_discard(self, *args):
        if not self.pages:
            return
        dialog = Adw.AlertDialog(heading=_("Discard Document?"),
                                 body=_("All {} pages will be deleted").format(len(self.pages)))
        dialog.add_response("cancel", _("Cancel"))
        dialog.add_response("discard", _("Discard"))
        dialog.set_response_appearance("discard", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_close_response("cancel")

        def response(dlg, resp):
            if resp == "discard":
                self._clear_document()

        dialog.connect("response", response)
        dialog.present(self)

    # ---- pages ----------------------------------------------------------------

    def show_document(self):
        if self.nav.get_visible_page().get_tag() != "document":
            self.nav.push(self.doc_page)

    def _refresh_pages(self):
        self._cards = []
        self.flow.remove_all()
        for i, page in enumerate(self.pages):
            self.flow.append(self._page_widget(i, page))
        self.doc_stack.set_visible_child_name("pages" if self.pages else "empty")
        n = len(self.pages)
        self.doc_page.set_title(_("1 Page") if n == 1 else _("{} Pages").format(n) if n else _("Document"))
        if self.pages:
            self.thumb_picture.set_from_paintable(self.pages[-1].thumb)
        else:
            self.thumb_picture.clear()

    def _page_widget(self, index, page):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        pic = Gtk.Picture(paintable=page.thumb, content_fit=Gtk.ContentFit.CONTAIN, can_shrink=True,
                          height_request=190, width_request=120)
        # A real button: taps work reliably on touchscreens, inside scrolling.
        open_btn = Gtk.Button(child=pic, tooltip_text=_("Edit Page"))
        open_btn.add_css_class("page-button")
        open_btn.connect("clicked", lambda *args: self.open_page(page))
        box.append(open_btn)
        row = Gtk.Box(spacing=2)
        label = Gtk.Label(label=f"{index + 1} · {FILTER_LABELS[page.resolved]}", hexpand=True, xalign=0,
                          margin_start=4, ellipsize=3)
        label.add_css_class("caption")
        label.add_css_class("dim-label")
        row.append(label)
        rot = Gtk.Button(icon_name="paperlight-rotate-right-symbolic", tooltip_text=_("Rotate"))
        rot.add_css_class("flat")
        rot.add_css_class("circular")
        rot.connect("clicked", lambda *args: self._rotate_page(page))
        delete = Gtk.Button(icon_name="user-trash-symbolic", tooltip_text=_("Delete Page"))
        delete.add_css_class("flat")
        delete.add_css_class("circular")
        delete.connect("clicked", lambda *args: self._delete_page(page))
        row.append(rot)
        row.append(delete)
        box.append(row)
        self._add_reorder_dnd(box, page)
        return box

    # ---- reordering by dragging ------------------------------------------------
    #
    # Touch: long-press a page until it lifts, then drag it. Without the long
    # press, a swipe scrolls the list and a tap opens the page as usual.
    # Mouse: just drag (a click still opens the page).

    def _add_reorder_dnd(self, card, page):
        self._cards.append((card, page))
        drag = Gtk.GestureDrag(propagation_phase=Gtk.PropagationPhase.CAPTURE)
        hold = Gtk.GestureLongPress(propagation_phase=Gtk.PropagationPhase.CAPTURE)
        hold.group(drag)  # one touch feeds both; claiming one claims both
        state = {"start": (0.0, 0.0), "touch": False}

        def begin(gesture, x, y):
            state["start"] = (x, y)
            device = gesture.get_device()
            state["touch"] = device is not None and device.get_source() == Gdk.InputSource.TOUCHSCREEN

        def held(gesture, x, y):
            if self._reorder is None:
                drag.set_state(Gtk.EventSequenceState.CLAIMED)  # stop scrolling, no tap
                self._reorder_begin(card, page, x, y)

        def update(gesture, dx, dy):
            x, y = state["start"][0] + dx, state["start"][1] + dy
            if self._reorder is None:
                if state["touch"] or (dx * dx + dy * dy) < 12 * 12:
                    return  # touch needs the long press; mouse a real movement
                drag.set_state(Gtk.EventSequenceState.CLAIMED)
                self._reorder_begin(card, page, x, y)
            if self._reorder is not None and self._reorder["page"] is page:
                self._reorder_move(card, x, y)

        def end(gesture, dx, dy):
            if self._reorder is not None and self._reorder["page"] is page:
                self._reorder_finish(commit=True)

        def cancel(gesture, sequence):
            if self._reorder is not None and self._reorder["page"] is page:
                self._reorder_finish(commit=False)

        drag.connect("drag-begin", begin)
        drag.connect("drag-update", update)
        drag.connect("drag-end", end)
        drag.connect("cancel", cancel)
        hold.connect("pressed", held)
        card.add_controller(drag)
        card.add_controller(hold)

    @staticmethod
    def _point(widget, target, x, y):
        ok, pt = widget.compute_point(target, Graphene.Point().init(x, y))
        return (pt.x, pt.y) if ok else None

    def _reorder_begin(self, card, page, x, y):
        self._reorder = {"page": page, "insert": None, "marked": None}
        card.add_css_class("lifted")
        self.drag_ghost.set_paintable(page.thumb)
        self.drag_ghost.set_visible(True)
        self._reorder_move(card, x, y)

    def _reorder_move(self, card, x, y):
        info = self._reorder
        pos = self._point(card, self.drag_layer, x, y)
        if pos is not None:
            self.drag_layer.move(self.drag_ghost, pos[0] - GHOST_W / 2, pos[1] - GHOST_H / 2)
        # Scroll when the finger is near the top or bottom edge.
        sp = self._point(card, self.doc_scroller, x, y)
        if sp is not None:
            adj = self.doc_scroller.get_vadjustment()
            h = self.doc_scroller.get_height()
            if sp[1] < 48:
                adj.set_value(adj.get_value() - 14)
            elif sp[1] > h - 48:
                adj.set_value(adj.get_value() + 14)
        # Find the drop position: before or after the card under the finger.
        fp = self._point(card, self.flow, x, y)
        if fp is None:
            return
        insert, mark, side = None, None, None
        for widget, page in self._cards:
            ok, rect = widget.compute_bounds(self.flow)
            if not ok:
                continue
            r = rect.get_x() + rect.get_width()
            b = rect.get_y() + rect.get_height()
            if rect.get_x() <= fp[0] <= r and rect.get_y() <= fp[1] <= b:
                before = fp[0] < rect.get_x() + rect.get_width() / 2
                insert = self.pages.index(page) + (0 if before else 1)
                mark, side = widget, ("drop-before" if before else "drop-after")
                break
        if insert is None and self._cards:
            # Below the last row: move to the end.
            last_widget = self._cards[-1][0]
            ok, rect = last_widget.compute_bounds(self.flow)
            if ok and fp[1] > rect.get_y() + rect.get_height():
                insert, mark, side = len(self.pages), last_widget, "drop-after"
        if info["marked"] is not None:
            info["marked"].remove_css_class("drop-before")
            info["marked"].remove_css_class("drop-after")
        info["insert"], info["marked"] = insert, mark
        if mark is not None:
            mark.add_css_class(side)

    def _reorder_finish(self, commit):
        info, self._reorder = self._reorder, None
        self.drag_ghost.set_visible(False)
        for widget, _page in self._cards:
            for cls in ("lifted", "drop-before", "drop-after"):
                widget.remove_css_class(cls)
        if commit and info["insert"] is not None and info["page"] in self.pages:
            i = self.pages.index(info["page"])
            j = info["insert"] - (1 if info["insert"] > i else 0)
            if i != j:
                self.pages.insert(j, self.pages.pop(i))
        # Rebuild after the gesture has finished with its widget.
        GLib.idle_add(lambda: self._refresh_pages() or GLib.SOURCE_REMOVE)

    def _move_page(self, page, where):
        if page not in self.pages:
            return
        i = self.pages.index(page)
        j = {"first": 0, "earlier": i - 1, "later": i + 1, "last": len(self.pages) - 1}[where]
        j = max(0, min(len(self.pages) - 1, j))
        if i == j:
            return
        self.pages.insert(j, self.pages.pop(i))
        self._refresh_pages()
        self._show_current_page()

    def _rotate_page(self, page):
        page.rotate()
        self._refresh_pages()
        if page is self.current_page:
            self._show_current_page()

    def _delete_page(self, page):
        if page is self.current_page and self.nav.get_visible_page() is self.page_view:
            self.nav.pop_to_tag("document")
        idx = self.pages.index(page)
        self.pages.remove(page)
        self._refresh_pages()
        self._update_controls()
        toast = Adw.Toast(title=_("Page deleted"), button_label=_("Undo"))

        def undo(*args):
            self.pages.insert(idx, page)
            self._refresh_pages()
            self._update_controls()

        toast.connect("button-clicked", undo)
        self.toasts.add_toast(toast)

    def _update_controls(self):
        n = len(self.pages)
        self.thumb_badge.set_label(str(n))
        self.thumb_badge.set_visible(n > 0)
        self.thumb_spinner.set_visible(self.processing > 0)
        self.thumb_btn.set_sensitive(n > 0)
        self.done_btn.set_sensitive(n > 0)
        self.save_btn.set_sensitive(n > 0 and not any(p.busy for p in self.pages)
                                    and not getattr(self, "_saving", False))
        if n == 0 and self.nav.get_visible_page().get_tag() == "document":
            self.doc_stack.set_visible_child_name("empty")

    def toast(self, text):
        self.toasts.add_toast(Adw.Toast(title=text))

    # ---- single page view (filters) ------------------------------------------

    def _build_page_view(self):
        view = Adw.ToolbarView()
        header = Adw.HeaderBar()
        delete = Gtk.Button(icon_name="user-trash-symbolic", tooltip_text=_("Delete Page"))
        delete.connect("clicked", lambda *args: self._delete_page(self.current_page))
        rotate = Gtk.Button(icon_name="paperlight-rotate-right-symbolic", tooltip_text=_("Rotate"))
        rotate.connect("clicked", lambda *args: self._rotate_page(self.current_page))
        move_menu = Gio.Menu()
        move_menu.append(_("Move to Start"), "win.move-page::first")
        move_menu.append(_("Move Earlier"), "win.move-page::earlier")
        move_menu.append(_("Move Later"), "win.move-page::later")
        move_menu.append(_("Move to End"), "win.move-page::last")
        self.move_button = Gtk.MenuButton(icon_name="view-more-symbolic", menu_model=move_menu,
                                          tooltip_text=_("Move Page"))
        header.pack_end(self.move_button)
        header.pack_end(delete)
        header.pack_end(rotate)
        view.add_top_bar(header)

        overlay = Gtk.Overlay()
        # Pinch, double-tap or Ctrl+scroll to zoom into the page.
        self.page_picture = ZoomView()
        self._zoomed_page = None
        self._zoomed_shape = None
        overlay.set_child(self.page_picture)
        self.page_spinner = make_spinner()
        self.page_spinner.set_visible(False)
        self.page_spinner.set_size_request(48, 48)
        self.page_spinner.set_halign(Gtk.Align.CENTER)
        self.page_spinner.set_valign(Gtk.Align.CENTER)
        overlay.add_overlay(self.page_spinner)
        view.set_content(overlay)

        bottom = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6,
                         margin_top=6, margin_bottom=12, margin_start=12, margin_end=12)
        row = Gtk.Box(homogeneous=True, halign=Gtk.Align.CENTER)
        row.add_css_class("linked")
        self.filter_buttons = {}
        group = None
        for key in process.FILTERS:
            btn = Gtk.ToggleButton(label=FILTER_LABELS[key], group=group)
            btn.set_size_request(72, -1)
            btn.connect("toggled", self._on_filter_toggled, key)
            group = group or btn
            self.filter_buttons[key] = btn
            row.append(btn)
        bottom.append(row)
        self.filter_hint = Gtk.Label(wrap=True, justify=Gtk.Justification.CENTER)
        self.filter_hint.add_css_class("caption")
        self.filter_hint.add_css_class("dim-label")
        bottom.append(self.filter_hint)
        bottom.append(self._build_adjust_controls())
        actions = Gtk.Box(spacing=6, homogeneous=True)
        corners = Gtk.Button(label=_("Adjust Corners"))
        corners.add_css_class("flat")
        corners.connect("clicked", lambda *args: self.open_corner_editor(self.current_page))
        apply_all = Gtk.Button(label=_("Apply to All Pages"))
        apply_all.add_css_class("flat")
        apply_all.connect("clicked", lambda *args: self._apply_filter_to_all(self.current_page.mode))
        actions.append(corners)
        actions.append(apply_all)
        bottom.append(actions)
        view.add_bottom_bar(bottom)
        return Adw.NavigationPage(title=_("Page"), tag="page", child=view)

    def open_page(self, page):
        self.current_page = page
        self._show_current_page()
        if self.nav.get_visible_page() is not self.page_view:
            self.nav.push(self.page_view)

    def _show_current_page(self):
        page = self.current_page
        if page is None or page not in self.pages:
            return
        self.page_view.set_title(_("{} / {}").format(self.pages.index(page) + 1, len(self.pages)))
        self.move_button.set_sensitive(len(self.pages) > 1)
        h, w = page.image.shape[:2]
        same_page = page is self._zoomed_page
        self._zoomed_page = page
        self.page_picture.set_page(texture_from_array(process.thumbnail(page.image, 1600)), (w, h),
                                   lambda img=page.image: texture_from_array(img),
                                   keep_zoom=same_page and page.image.shape[:2] == self._zoomed_shape)
        self._zoomed_shape = page.image.shape[:2]
        self._syncing = True
        self.filter_buttons[page.mode].set_active(True)
        self._syncing = False
        hints = {
            "auto": _("Color or gray, chosen per page (now: {})").format(FILTER_LABELS[page.resolved]),
            "color": _("Keeps the colors, whitens the paper"),
            "gray": _("Grayscale with clean, white paper"),
            "bw": _("Pure black and white; smallest PDF, sharpest text"),
        }
        self.filter_hint.set_label(hints[page.mode])
        self.filter_hint.set_visible(page.mode == "auto")  # says what Auto picked
        self._sync_adjust_controls(page)
        self.page_spinner.set_visible(page.busy)

    def _on_filter_toggled(self, button, key):
        if not button.get_active() or getattr(self, "_syncing", False) or self.current_page is None:
            return
        page = self.current_page
        if page.mode != key:
            # Drop a pending slider update; the new filter replaces it.
            for attr in ("_adjust_preview_id", "_adjust_final_id"):
                if getattr(self, attr, 0):
                    GLib.source_remove(getattr(self, attr))
                    setattr(self, attr, 0)
            if page.busy and (getattr(self, "_adjust_pending", None) is page):
                page.generation += 1
                page.busy = False
            self._render_pages([page], key)

    def _apply_filter_to_all(self, mode):
        src = self.current_page
        changed = []
        for p in self.pages:
            if p.mode != mode or p.settings(mode) != src.settings(mode):
                if mode == "bw":
                    p.bw = dict(src.bw)
                else:
                    p.tone = dict(src.tone)
                p.generation += 1
                changed.append(p)
        self._render_pages(changed, mode)
        self.toast(_("Filter applied to all pages"))

    # ---- adjustment sliders -------------------------------------------------------
    #
    # Every filter has two sliders: Lighter/Darker, plus Keep dots/Remove dots
    # for B&W or Softer/Stronger for Color, Gray and Auto.

    SECOND_SLIDER = {
        "bw": ("cleanup", 0.0, 1.0, "Keep dots", "Remove dots"),
        "tone": ("strength", -1.0, 1.0, "Softer", "Stronger"),
    }

    def _build_adjust_controls(self):
        grid = Gtk.Grid(column_spacing=8, row_spacing=2, margin_start=6, margin_end=6)
        self.adjust_scales, self.adjust_labels = [], []
        for row in range(2):
            scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, -1.0, 1.0, 0.05)
            scale.set_draw_value(False)
            scale.set_hexpand(True)
            scale.connect("value-changed", self._on_adjust_changed, row)
            labels = []
            for col in (0, 2):
                label = Gtk.Label(xalign=1 if col == 0 else 0)
                label.add_css_class("caption")
                label.add_css_class("dim-label")
                grid.attach(label, col, row, 1, 1)
                labels.append(label)
            grid.attach(scale, 1, row, 1, 1)
            self.adjust_scales.append(scale)
            self.adjust_labels.append(labels)
        reset = Gtk.Button(label=_("Reset"), halign=Gtk.Align.CENTER)
        reset.add_css_class("flat")
        reset.add_css_class("small-button")
        reset.connect("clicked", self._on_adjust_reset)
        grid.attach(reset, 0, 2, 3, 1)
        return grid

    def _slider_layout(self, mode):
        """[(key, low, high, left label, right label, default)] for both sliders."""
        group = "bw" if mode == "bw" else "tone"
        defaults = process.BW_DEFAULTS if group == "bw" else process.TONE_DEFAULTS
        key2, lo2, hi2, left2, right2 = self.SECOND_SLIDER[group]
        return [("darkness", -1.0, 1.0, _("Lighter"), _("Darker"), defaults["darkness"]),
                (key2, lo2, hi2, _(left2), _(right2), defaults[key2])]

    def _sync_adjust_controls(self, page):
        self._syncing = True
        settings = page.settings()
        for scale, labels, (key, lo, hi, left, right, default) in zip(
                self.adjust_scales, self.adjust_labels, self._slider_layout(page.mode)):
            scale.set_range(lo, hi)
            scale.clear_marks()
            scale.add_mark(default, Gtk.PositionType.BOTTOM, None)
            scale.set_value(settings[key])
            scale.update_property([Gtk.AccessibleProperty.LABEL], [f"{left} – {right}"])
            labels[0].set_label(left)
            labels[1].set_label(right)
        self._syncing = False

    def _on_adjust_reset(self, *args):
        for scale, (key, lo, hi, left, right, default) in zip(
                self.adjust_scales, self._slider_layout(self.current_page.mode)):
            scale.set_value(default)

    def _on_adjust_changed(self, scale, row):
        page = self.current_page
        if getattr(self, "_syncing", False) or page is None:
            return
        key = self._slider_layout(page.mode)[row][0]
        settings = page.settings()
        settings[key] = round(scale.get_value(), 2)
        page.generation += 1
        # The last settings are used for new pages.
        self.config["bw" if page.mode == "bw" else "tone"] = dict(settings)
        save_config(self.config)
        # Quick preview right away, full quality once the slider rests.
        self._adjust_pending = page
        self._schedule("_adjust_preview_id", 60, lambda: self._adjust_preview(page))
        self._schedule("_adjust_final_id", 600, lambda: self._adjust_final(page))

    def _schedule(self, attr, delay, func):
        old = getattr(self, attr, 0)
        if old:
            GLib.source_remove(old)

        def run():
            setattr(self, attr, 0)
            func()
            return GLib.SOURCE_REMOVE

        setattr(self, attr, GLib.timeout_add(delay, run))

    def _adjust_preview(self, page):
        generation, mode, settings = page.generation, page.mode, dict(page.settings())

        def work():
            src = page.preview_source()
            if mode == "bw":
                img = process.binarize(process.bw_source(src), settings["darkness"], settings["cleanup"],
                                       upscale=False)
            else:
                img, _resolved = process.enhance(src, mode, tone=settings)
            GLib.idle_add(show, img)

        def show(img):
            if page is self.current_page and page.generation == generation and page.image is not None:
                h, w = page.image.shape[:2]  # keep the full page's geometry for zooming
                self.page_picture.set_page(texture_from_array(img), (w, h), None, keep_zoom=True)
            return GLib.SOURCE_REMOVE

        threading.Thread(target=work, daemon=True).start()

    def _adjust_final(self, page):
        generation = page.generation
        page.busy = True
        self._update_controls()

        def work():
            try:
                result = page.build(mode=page.mode)
            except Exception as e:
                result = e
            GLib.idle_add(done, result)

        def done(result):
            if page.generation != generation:
                return GLib.SOURCE_REMOVE  # a newer change is on its way
            page.busy = False
            self._adjust_pending = None
            if isinstance(result, Exception):
                self.toast(_("Couldn't update the page: {}").format(result))
            elif page in self.pages:
                page.set_result(*result)
                self._refresh_pages()
                if page is self.current_page:
                    self._show_current_page()
            self._update_controls()
            return GLib.SOURCE_REMOVE

        threading.Thread(target=work, daemon=True).start()

    def _render_pages(self, pages, mode, corners=KEEP):
        """Re-filter (and re-crop, with `corners`) pages in the background."""
        pages = [p for p in pages if not p.busy]
        if not pages:
            return
        for p in pages:
            p.busy = True
            p.mode = mode
        self._show_current_page()
        self.save_btn.set_sensitive(False)

        def work():
            for page in pages:
                try:
                    result = page.build(corners, mode)
                except Exception as e:
                    result = e
                GLib.idle_add(done, page, result)
            GLib.idle_add(finished)

        def done(page, result):
            page.busy = False
            if isinstance(result, Exception):
                self.toast(_("Couldn't update the page: {}").format(result))
            else:
                if corners is not KEEP:
                    page.corners = corners
                page.set_result(*result)
            self._refresh_pages()
            if page is self.current_page:
                self._show_current_page()

        def finished():
            self._update_controls()

        threading.Thread(target=work, daemon=True).start()

    # ---- corner editor ------------------------------------------------------------

    def _build_corner_page(self):
        view = Adw.ToolbarView()
        header = Adw.HeaderBar(show_start_title_buttons=False, show_end_title_buttons=False)
        cancel = Gtk.Button(label=_("Cancel"))
        cancel.connect("clicked", lambda *args: self.nav.pop())
        apply = Gtk.Button(label=_("Apply"))
        apply.add_css_class("suggested-action")
        apply.connect("clicked", lambda *args: self._apply_corners())
        header.pack_start(cancel)
        header.pack_end(apply)
        view.add_top_bar(header)

        self.corner_editor = CornerEditor()
        self.corner_editor.add_css_class("camera-view")
        view.set_content(self.corner_editor)

        bar = Gtk.Box(spacing=6, homogeneous=True, margin_top=6, margin_bottom=12, margin_start=12, margin_end=12)
        detect = Gtk.Button(label=_("Detect Again"))
        detect.add_css_class("flat")
        detect.connect("clicked", lambda *args: self._redetect_corners())
        whole = Gtk.Button(label=_("Whole Photo"))
        whole.add_css_class("flat")
        whole.connect("clicked", lambda *args: self.corner_editor.set_corners(None))
        bar.append(detect)
        bar.append(whole)
        view.add_bottom_bar(bar)
        # No back button or swipe: dragging a corner near the edge must not
        # leave the page. Cancel and Apply leave it explicitly.
        return Adw.NavigationPage(title=_("Adjust Corners"), tag="corners", child=view, can_pop=False)

    def open_corner_editor(self, page):
        if page is None or page not in self.pages or page.busy:
            return
        if not hasattr(self, "corner_page"):
            self.corner_page = self._build_corner_page()
        self.corner_target = page
        self._corner_original = page.original()
        self.corner_editor.set_image(process.thumbnail(self._corner_original, 1600), page.corners)
        self.nav.push(self.corner_page)

    def _redetect_corners(self):
        corners = process.find_corners(self._corner_original, self.camera.detector)
        if corners is None:
            self.toast(_("No page edges found"))
        else:
            self.corner_editor.set_corners(corners)

    def _apply_corners(self):
        page = self.corner_target
        corners = self.corner_editor.corners.copy()
        if not is_convex(corners):
            self.toast(_("The corners cross each other"))
            return
        full = bool(np.allclose(corners, [[0, 0], [1, 0], [1, 1], [0, 1]]))
        self.nav.pop()
        self._corner_original = None
        if page in self.pages:
            # "Whole photo" is stored as no corners: the photo is used as is.
            self._render_pages([page], page.mode, corners=None if full else corners)
