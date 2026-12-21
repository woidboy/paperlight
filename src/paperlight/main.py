# SPDX-License-Identifier: GPL-3.0-or-later

import os
import sys
from gettext import gettext as _

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, Gtk  # noqa: E402

from .window import PaperlightWindow  # noqa: E402

APP_ID = "io.github.woidboy.Paperlight"


class PaperlightApplication(Adw.Application):
    def __init__(self, version):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        self.version = version
        self.create_action("quit", lambda *args: self.quit(), ["<Ctrl>q"])
        self.create_action("about", self.on_about)

    def do_startup(self):
        Adw.Application.do_startup(self)
        css = Gtk.CssProvider()
        css.load_from_path(os.path.join(os.path.dirname(__file__), "style.css"))
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), css,
                                                  Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

    def do_activate(self):
        win = self.props.active_window or PaperlightWindow(application=self)
        win.present()

    def on_about(self, *args):
        about = Adw.AboutDialog(
            application_name=_("Paperlight"),
            application_icon=APP_ID,
            developer_name="woidboy",
            version=self.version,
            comments=_("Scan documents to PDF with your phone's camera. "
                       "Inspired by FairScan for Android."),
            website="https://github.com/woidboy/paperlight",
            issue_url="https://github.com/woidboy/paperlight/issues",
            license_type=Gtk.License.GPL_3_0,
        )
        about.add_acknowledgement_section(_("Document detection model"), [
            "FairScan segmentation model by Pierre-Yves Nicolas https://github.com/pynicolas/fairscan-segmentation-model",
        ])
        about.add_acknowledgement_section(_("Inspired by"), ["FairScan https://github.com/pynicolas/FairScan"])
        about.present(self.props.active_window)

    def create_action(self, name, callback, shortcuts=None):
        action = Gio.SimpleAction.new(name, None)
        action.connect("activate", callback)
        self.add_action(action)
        if shortcuts:
            self.set_accels_for_action(f"app.{name}", shortcuts)


def main(version):
    return PaperlightApplication(version).run(sys.argv)
