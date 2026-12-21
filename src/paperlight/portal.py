# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal client for the xdg-desktop-portal Camera interface.

Inside a Flatpak the app can't open camera devices. Instead it asks the
portal for access; the portal then hands over a PipeWire connection that
can only see camera nodes. On a phone those nodes come from the host's
libcamera through PipeWire's libcamera plugin.
"""

from gi.repository import Gio, GLib

BUS_NAME = "org.freedesktop.portal.Desktop"
OBJECT_PATH = "/org/freedesktop/portal/desktop"
CAMERA_IFACE = "org.freedesktop.portal.Camera"
REQUEST_IFACE = "org.freedesktop.portal.Request"

_token_counter = 0


def in_flatpak():
    return GLib.file_test("/.flatpak-info", GLib.FileTest.EXISTS)


class CameraPortal:
    def __init__(self):
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self._signal_id = None

    def is_camera_present(self):
        try:
            res = self.bus.call_sync(BUS_NAME, OBJECT_PATH, "org.freedesktop.DBus.Properties", "Get",
                                     GLib.Variant("(ss)", (CAMERA_IFACE, "IsCameraPresent")),
                                     GLib.VariantType("(v)"), Gio.DBusCallFlags.NONE, 5000, None)
            return bool(res.unpack()[0])
        except GLib.Error:
            return None  # unknown: portal missing or too old

    def open_camera(self, callback):
        """Ask for camera access, then call callback(fd, None) or callback(None, message)."""
        global _token_counter
        _token_counter += 1
        token = f"paperlight{_token_counter}"
        sender = self.bus.get_unique_name()[1:].replace(".", "_")
        request_path = f"{OBJECT_PATH}/request/{sender}/{token}"

        def on_response(conn, sender_name, path, iface, signal, params):
            if self._signal_id is not None:
                self.bus.signal_unsubscribe(self._signal_id)
                self._signal_id = None
            response, _results = params.unpack()
            if response == 0:
                self._open_remote(callback)
            elif response == 1:
                callback(None, "Camera access was denied")
            else:
                callback(None, "Camera access failed")

        # Subscribe before calling so a fast reply isn't missed.
        self._signal_id = self.bus.signal_subscribe(BUS_NAME, REQUEST_IFACE, "Response", request_path, None,
                                                    Gio.DBusSignalFlags.NO_MATCH_RULE, on_response)

        def on_called(bus, res):
            try:
                bus.call_finish(res)
            except GLib.Error as e:
                if self._signal_id is not None:
                    bus.signal_unsubscribe(self._signal_id)
                    self._signal_id = None
                callback(None, f"The camera portal isn't available: {e.message}")

        self.bus.call(BUS_NAME, OBJECT_PATH, CAMERA_IFACE, "AccessCamera",
                      GLib.Variant("(a{sv})", ({"handle_token": GLib.Variant("s", token)},)),
                      GLib.VariantType("(o)"), Gio.DBusCallFlags.NONE, -1, None, on_called)

    def _open_remote(self, callback):
        def on_opened(bus, res):
            try:
                result, fd_list = bus.call_with_unix_fd_list_finish(res)
                fd = fd_list.get(result.unpack()[0])
            except GLib.Error as e:
                callback(None, f"Couldn't connect to PipeWire: {e.message}")
                return
            callback(fd, None)

        self.bus.call_with_unix_fd_list(BUS_NAME, OBJECT_PATH, CAMERA_IFACE, "OpenPipeWireRemote",
                                        GLib.Variant("(a{sv})", ({},)), GLib.VariantType("(h)"),
                                        Gio.DBusCallFlags.NONE, -1, None, None, on_opened)
