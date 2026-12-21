# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera capture with libcamera, through one of two GStreamer backends.

* portal: inside a Flatpak (the default there). Camera access is requested
  from xdg-desktop-portal, which returns a PipeWire connection. PipeWire on
  the host gets the frames from the system's libcamera (PipeWire's libcamera
  plugin), and pipewiresrc streams them into the app. Nothing camera-related
  is bundled in the Flatpak.
* libcamera: for native installs (the default outside Flatpak). Uses the
  system's libcamera directly through its GStreamer element, libcamerasrc.

Set PAPERLIGHT_CAMERA_BACKEND=portal|libcamera to force one.

Frames are pulled from an appsink into numpy arrays. That gives the UI a
preview texture and gives the document detector the same pixels, so no
extra GStreamer GTK sink is needed.

Set PAPERLIGHT_CAMERA_SRC to another GStreamer source description (for
example "videotestsrc pattern=ball") to try the app without a camera.
"""

import os
import threading
import time

import cv2
import gi
import numpy as np

gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import GLib, GObject, Gst, GstVideo  # noqa: E402

from . import portal  # noqa: E402
from .detect import DocumentDetector, QuadSmoother  # noqa: E402

Gst.init(None)

# The source picks a camera mode that matches these. The first caps that
# negotiate are kept.
CAPS_CANDIDATES = [
    "video/x-raw,width=1920,height=1080",
    "video/x-raw,width=1600,height=1200",
    "video/x-raw,width=1280,height=720",
    "video/x-raw",
]
PREVIEW_MAX_SIDE = 960
DETECT_INTERVAL = 0.12  # seconds
FIRST_FRAME_TIMEOUT = 6  # seconds before a silent camera is restarted
START_ATTEMPTS = 3  # full restarts before giving up and showing an error
DISCOVERY_TIMEOUT = 6.0  # seconds to wait for PipeWire to list the cameras


def debug(msg):
    if os.environ.get("PAPERLIGHT_DEBUG"):
        print(f"[paperlight] {msg}", flush=True)


def _props_dict(device):
    props = device.get_properties()
    out = {}
    if props is not None:
        for i in range(props.n_fields()):
            key = props.nth_field_name(i)
            try:
                out[key] = props.get_value(key)
            except TypeError:
                pass
    return out


def _is_libcamera(props):
    return (props.get("device.api") == "libcamera"
            or str(props.get("object.path", "")).startswith("libcamera")
            or any(k.startswith("api.libcamera") for k in props))


def _sort_key(props):
    location = str(props.get("api.libcamera.location", "")).lower()
    return {"back": 0, "1": 0, "front": 1, "0": 1}.get(location, 2)


_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def parse_orientation(tag):
    """GStreamer image-orientation tag -> (clockwise degrees, mirror afterwards).

    The tag says how to turn the frame to display it upright; videoflip uses
    the same mapping ("flip-rotate-90" = rotate 90° clockwise, then mirror).
    """
    if not tag:
        return None
    flip = tag.startswith("flip-")
    try:
        deg = int(tag.rsplit("-", 1)[-1])
    except ValueError:
        return None
    return (deg % 360, flip) if deg % 90 == 0 else None


def orient(frame, degrees, flip=False):
    if degrees % 360:
        frame = cv2.rotate(frame, _ROTATE[degrees % 360])
    if flip:
        frame = cv2.flip(frame, 1)
    return frame


def _mounting_rotation(props):
    """libcamera's Rotation property: the sensor's counter-clockwise mounting angle.

    Exposed by PipeWire's libcamera plugin and newer libcamerasrc device
    providers. Undoing it takes the same angle counter-clockwise.
    """
    for key in ("api.libcamera.rotation", "api.libcamera.mounting-rotation"):
        if key in props:
            try:
                return int(props[key]) % 360
            except (TypeError, ValueError):
                pass
    return None


class CameraDevice:
    def __init__(self, display_name, device=None, fd=-1, camera_name=None):
        self.display_name = display_name
        self.device = device
        self.fd = fd
        self.camera_name = camera_name
        self.mounting_rotation = _mounting_rotation(_props_dict(device)) if device is not None else None

    def create_source(self):
        if self.device is not None:
            src = self.device.create_element(None)
        else:
            src = Gst.ElementFactory.make("libcamerasrc", None)
            if src is not None and self.camera_name:
                src.set_property("camera-name", self.camera_name)
        if src is not None and self.fd >= 0 and src.find_property("fd"):
            # Each consumer closes the connection it is given, so hand out copies
            # and keep the portal's fd for later restarts.
            src.set_property("fd", os.dup(self.fd))
        return src


def list_libcamera_cameras():
    """Cameras seen by libcamerasrc (native backend)."""
    if Gst.ElementFactory.find("libcamerasrc") is None:
        return None
    cams = []
    monitor = Gst.DeviceMonitor.new()
    monitor.add_filter("Video/Source", None)
    if monitor.start():
        for dev in monitor.get_devices():
            el = dev.create_element(None)
            if el is None or el.get_factory().get_name() != "libcamerasrc":
                continue
            name = el.get_property("camera-name") if el.find_property("camera-name") else None
            cams.append((_sort_key(_props_dict(dev)), CameraDevice(dev.get_display_name(), dev, camera_name=name)))
        monitor.stop()
    cams.sort(key=lambda c: c[0])
    # The libcamera device provider may be missing; let libcamerasrc pick.
    return [c for _, c in cams] or [CameraDevice("Camera")]


def list_pipewire_cameras(fd):
    """Camera nodes visible through the portal's PipeWire connection."""
    factory = Gst.DeviceProviderFactory.find("pipewiredeviceprovider")
    if factory is None:
        return None
    provider = factory.get()
    if provider.find_property("fd"):
        provider.set_property("fd", os.dup(fd))
    found = []
    if provider.start():
        found = [d for d in provider.get_devices() if d.has_classes("Video/Source")]
        provider.stop()
    cams = [(dev, _props_dict(dev)) for dev in found]
    # Prefer the nodes that come from libcamera. Hosts often expose the same
    # sensor as V4L2 nodes too, and those don't work on most phones.
    libcamera = [c for c in cams if _is_libcamera(c[1])]
    cams = libcamera or cams
    cams.sort(key=lambda c: _sort_key(c[1]))
    return [CameraDevice(dev.get_display_name(), dev, fd=fd) for dev, _ in cams]


def default_backend():
    forced = os.environ.get("PAPERLIGHT_CAMERA_BACKEND")
    if forced in ("portal", "libcamera"):
        return forced
    return "portal" if portal.in_flatpak() else "libcamera"


class Camera(GObject.Object):
    __gsignals__ = {
        "frame": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "error": (GObject.SignalFlags.RUN_FIRST, None, (str,)),
        "devices-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self):
        super().__init__()
        self.backend = default_backend()
        self.devices = []
        self.index = 0
        self.user_rotation = 0  # extra clockwise correction chosen by the user
        self._stream_orientation = None  # from the image-orientation tag
        self.detector = DocumentDetector()
        self._smoother = QuadSmoother()
        self._lock = threading.Lock()
        self._frame = None
        self._preview = None
        self._quad = None
        self._pipeline = None
        self._bus_watch = None
        self._idle_pending = False
        self._last_detect = 0.0
        self._caps_index = 0
        self._got_frame = False
        self._portal = None
        self._pw_fd = -1
        self._requesting = False
        self._timeout_id = 0
        self._teardown_thread = None
        self._deferred_id = 0
        self._discovered = False
        self._wanted = False
        self._attempts = 0
        self._discovery_deadline = 0.0
        self.running = False

    @property
    def available(self):
        return bool(self.devices)

    @property
    def current(self):
        return self.devices[self.index] if self.devices else None

    # ---- discovery ----------------------------------------------------------

    def _discover(self):
        """Find cameras; calls _on_discovered() now or once the portal answers."""
        if os.environ.get("PAPERLIGHT_CAMERA_SRC"):
            self._set_devices([CameraDevice("Test source")])
            return
        if self.backend == "libcamera":
            cams = list_libcamera_cameras()
            if cams is None:
                self.emit("error", "libcamera's GStreamer plugin (libcamerasrc) isn't installed")
                return
            self._set_devices(cams)
            return
        if self._requesting:
            return
        try:
            self._portal = self._portal or portal.CameraPortal()
        except GLib.Error as e:
            self.emit("error", f"No session bus: {e.message}")
            return
        # IsCameraPresent can still be false while PipeWire is starting up or
        # libcamera is enumerating, so it's only logged.
        debug(f"portal IsCameraPresent={self._portal.is_camera_present()}")
        self._requesting = True
        self._portal.open_camera(self._on_portal_reply)

    def _on_portal_reply(self, fd, error):
        self._requesting = False
        if fd is None:
            self.emit("error", error)
            return
        self._pw_fd = fd
        self._discovery_deadline = time.monotonic() + DISCOVERY_TIMEOUT
        self._poll_pipewire()

    def _poll_pipewire(self):
        """PipeWire may still be adding the camera nodes; ask again until it has."""
        cams = list_pipewire_cameras(self._pw_fd)
        if cams is None:
            self.emit("error", "GStreamer's PipeWire plugin is missing")
            return GLib.SOURCE_REMOVE
        if cams:
            debug(f"cameras: {[c.display_name for c in cams]}")
            self._set_devices(cams)
            return GLib.SOURCE_REMOVE
        if time.monotonic() < self._discovery_deadline:
            debug("no camera nodes yet, asking PipeWire again")
            GLib.timeout_add(300, self._poll_pipewire)
            return GLib.SOURCE_REMOVE
        self.emit("error", "No camera was found. Is PipeWire's libcamera plugin installed?")
        return GLib.SOURCE_REMOVE

    def _set_devices(self, cams):
        self.devices = cams
        self.index = min(self.index, len(cams) - 1)
        self._discovered = True
        self.emit("devices-changed")
        if self._wanted:
            self._caps_index = 0
            self._build_and_play()

    # ---- life cycle -------------------------------------------------------

    def start(self):
        self._wanted = True
        if self.running:
            return
        if not self._discovered:
            self._discover()
            return
        self._caps_index = 0
        self._build_and_play()

    def stop(self):
        self._wanted = False
        if self._deferred_id:
            GLib.source_remove(self._deferred_id)
            self._deferred_id = 0
        self._teardown()

    def retry(self):
        """Start over, including finding the cameras again."""
        self.stop()
        self._discovered = False
        self._attempts = 0
        self.start()

    def _teardown(self):
        self.running = False
        if self._timeout_id:
            GLib.source_remove(self._timeout_id)
            self._timeout_id = 0
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            if self._bus_watch is not None:
                pipeline.get_bus().remove_signal_watch()
                pipeline.get_bus().disconnect(self._bus_watch)
            self._bus_watch = None
            # State changes can block (pipewiresrc waits for the session
            # manager), so never do them on the UI thread.
            self._teardown_thread = threading.Thread(target=pipeline.set_state, args=(Gst.State.NULL,), daemon=True)
            self._teardown_thread.start()
        with self._lock:
            self._frame = self._preview = self._quad = None
        self._smoother = QuadSmoother()

    def switch(self):
        if len(self.devices) < 2:
            return
        self.stop()
        self.index = (self.index + 1) % len(self.devices)
        self.start()

    def _build_and_play(self):
        # Let the previous pipeline release the camera first.
        if self._teardown_thread is not None and self._teardown_thread.is_alive():
            if not self._deferred_id:
                self._deferred_id = GLib.timeout_add(50, self._deferred_play)
            return
        self._teardown_thread = None
        self._do_build_and_play()

    def _deferred_play(self):
        self._deferred_id = 0
        if self._wanted and not self.running:
            self._build_and_play()
        return GLib.SOURCE_REMOVE

    def _do_build_and_play(self):
        dev = self.current
        custom = os.environ.get("PAPERLIGHT_CAMERA_SRC")
        try:
            src = Gst.parse_bin_from_description(custom, True) if custom else dev.create_source()
        except GLib.Error as e:
            self.emit("error", e.message)
            return
        if src is None:
            self.emit("error", "Couldn't create the camera source")
            return
        pipeline = Gst.Pipeline.new("camera")
        camcaps = Gst.ElementFactory.make("capsfilter", None)
        camcaps.set_property("caps", Gst.Caps.from_string(CAPS_CANDIDATES[self._caps_index]))
        convert = Gst.ElementFactory.make("videoconvert", None)
        rgbcaps = Gst.ElementFactory.make("capsfilter", None)
        rgbcaps.set_property("caps", Gst.Caps.from_string("video/x-raw,format=RGB"))
        sink = Gst.ElementFactory.make("appsink", None)
        sink.set_property("emit-signals", True)
        sink.set_property("max-buffers", 1)
        sink.set_property("drop", True)
        sink.set_property("sync", False)
        sink.connect("new-sample", self._on_sample)
        for el in (src, camcaps, convert, rgbcaps, sink):
            pipeline.add(el)
        if not (src.link(camcaps) and camcaps.link(convert) and convert.link(rgbcaps) and rgbcaps.link(sink)):
            self.emit("error", "Couldn't link the camera pipeline")
            return
        # pipewiresrc and libcamerasrc report the sensor's mounting rotation
        # as an image-orientation tag; honour it like videoflip would.
        self._stream_orientation = None
        camcaps.get_static_pad("sink").add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, self._on_event)
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        self._bus_watch = bus.connect("message", self._on_bus_message)
        self._pipeline = pipeline
        self._got_frame = False
        self.running = True
        self._timeout_id = GLib.timeout_add_seconds(FIRST_FRAME_TIMEOUT, self._on_first_frame_timeout, pipeline)

        def play():
            if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                GLib.idle_add(self._on_play_failed, pipeline)

        threading.Thread(target=play, daemon=True).start()

    def _on_play_failed(self, pipeline):
        if pipeline is self._pipeline:
            self._retry_or_fail("The camera couldn't be started")
        return GLib.SOURCE_REMOVE

    def _on_first_frame_timeout(self, pipeline):
        self._timeout_id = 0
        if pipeline is self._pipeline and not self._got_frame:
            debug("no frames yet; restarting the camera")
            self._teardown()
            self._restart_later("The camera didn't send any images")
        return GLib.SOURCE_REMOVE

    def _retry_or_fail(self, message):
        self._teardown()
        if not self._got_frame and self._caps_index + 1 < len(CAPS_CANDIDATES):
            self._caps_index += 1
            debug(f"trying caps {CAPS_CANDIDATES[self._caps_index]}")
            self._build_and_play()
        else:
            self._restart_later(message)

    def _restart_later(self, message):
        """The camera is often still busy right after start-up (or after another
        app used it), so try again a few times before reporting an error."""
        if self._wanted and self._attempts + 1 < START_ATTEMPTS:
            self._attempts += 1
            self._caps_index = 0
            debug(f"{message}; retrying ({self._attempts}/{START_ATTEMPTS - 1})")
            if self._deferred_id:
                GLib.source_remove(self._deferred_id)
            self._deferred_id = GLib.timeout_add(1000, self._deferred_play)
        else:
            self._attempts = 0
            self.emit("error", message)

    def _on_bus_message(self, bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            err, debug = msg.parse_error()
            if os.environ.get("PAPERLIGHT_DEBUG"):
                print(f"Camera error (caps {CAPS_CANDIDATES[self._caps_index]}): {err.message}\n{debug}")
            self._retry_or_fail(err.message)

    # ---- streaming thread -------------------------------------------------

    def _on_event(self, pad, probe_info):
        event = probe_info.get_event()
        if event is not None and event.type == Gst.EventType.TAG:
            ok, value = event.parse_tag().get_string(Gst.TAG_IMAGE_ORIENTATION)
            if ok:
                parsed = parse_orientation(value)
                if parsed is not None:
                    self._stream_orientation = parsed
        return Gst.PadProbeReturn.OK

    def base_orientation(self):
        """Correction from the camera itself: the stream's tag, else libcamera's property."""
        if self._stream_orientation is not None:
            return self._stream_orientation
        dev = self.current
        if dev is not None and dev.mounting_rotation:
            return ((360 - dev.mounting_rotation) % 360, False)
        return (0, False)

    def _on_sample(self, sink):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR
        info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        buf = sample.get_buffer()
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.ERROR
        try:
            w, h, stride = info.width, info.height, info.stride[0]
            arr = np.frombuffer(mapinfo.data, dtype=np.uint8, count=stride * h).reshape(h, stride)
            frame = arr[:, : w * 3].reshape(h, w, 3).copy()
        finally:
            buf.unmap(mapinfo)

        degrees, flip = self.base_orientation()
        frame = orient(frame, degrees + self.user_rotation, flip)
        fh, fw = frame.shape[:2]
        s = PREVIEW_MAX_SIDE / max(fh, fw)
        preview = cv2.resize(frame, (int(fw * s), int(fh * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame

        now = time.monotonic()
        quad = self._quad
        if now - self._last_detect >= DETECT_INTERVAL:
            self._last_detect = now
            quad = self._smoother.update(self.detector.detect(preview))

        with self._lock:
            self._frame, self._preview, self._quad = frame, preview, quad
            self._got_frame = True
            if self._idle_pending:
                return Gst.FlowReturn.OK
            self._idle_pending = True
        GLib.idle_add(self._emit_frame)
        return Gst.FlowReturn.OK

    def _emit_frame(self):
        with self._lock:
            self._idle_pending = False
        self._attempts = 0
        if self.running:
            self.emit("frame")
        return GLib.SOURCE_REMOVE

    # ---- accessors (main thread) -----------------------------------------

    def get_preview(self):
        with self._lock:
            return self._preview, (None if self._quad is None else self._quad.copy())

    def capture(self):
        """Latest full-resolution frame plus the detected corners (0..1)."""
        with self._lock:
            if self._frame is None:
                return None, None
            return self._frame.copy(), (None if self._quad is None else self._quad.copy())
