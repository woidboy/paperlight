# Paperlight

A document scanner for Linux phones and desktops, written with GTK 4 and
libadwaita for GNOME 51. It works like [FairScan](https://github.com/pynicolas/FairScan)
for Android: point the camera at a page, and the app finds the edges, straightens
the page, cleans it up and saves the pages as a PDF. Everything runs on the device.

The camera is read with the **system's libcamera**; nothing camera-related is
bundled or compiled:

- **Flatpak:** the app asks the Camera portal for access. The portal hands it a
  PipeWire connection, and PipeWire on the host reads the camera through its
  libcamera plugin. This is how GNOME's Snapshot camera app works too.
- **Native install:** the app uses libcamera's GStreamer element, `libcamerasrc`,
  directly.

Set `PAPERLIGHT_CAMERA_BACKEND=portal` or `libcamera` to override the choice.

<p align="center">
  <img src="data/screenshots/scan.png" width="200" alt="Scanning: the detected page is outlined in the live camera image">
  <img src="data/screenshots/pages.png" width="200" alt="The scanned pages of a document, each with its filter">
  <img src="data/screenshots/page.png" width="200" alt="A page with filter buttons and adjustment sliders">
  <img src="data/screenshots/corners.png" width="200" alt="Adjusting the page corners by hand">
</p>

## Features

- Live preview with the detected page outlined. Pages are found with
  FairScan's trained segmentation model (run with OpenCV), which copes with
  low contrast, shadows and busy backgrounds; classic edge detection is the
  fallback if the model is missing
- Perspective correction, with the page's true proportions recovered from the
  camera geometry
- Filters per page: **Auto** (colour or grey, decided per page), **Color**,
  **Gray** and **B&W** (true black and white with a local threshold that
  ignores shadows). All of them even out the lighting and whiten the paper.
  Two sliders per filter fine-tune the result: Lighter/Darker, plus
  Softer/Stronger (Color, Gray, Auto) or Keep dots/Remove dots (B&W); the last
  settings are used for new pages
  Tap a page to change its filter, or apply one to all pages; the filter for
  new pages is set in the main menu
- Black-and-white pages are stored as 1-bit images in the PDF: lossless and
  about a tenth of the size
- Multi-page documents: review, rotate, delete (with undo), then save as PDF
- Adjust the page corners by hand when detection misses: drag the handles
  (a magnifier shows the corner under your finger), detect again, or use the
  whole photo. When no page is found at capture, a notification offers this
- **Searchable PDFs:** text recognition (Tesseract) adds an invisible text
  layer, so the text can be searched, selected and copied. Choose the
  languages in Preferences; the Flatpak includes English, German, French,
  Spanish, Italian, Dutch and Portuguese
- Zoom into a scanned page: pinch, double-tap, or Ctrl + scroll wheel
- Reorder pages: long-press a page in the overview and drag it (with a mouse,
  just drag), or use the Move menu in a page's view
- After saving: open the PDF, show it in its folder, or start a new document
- Import existing photos from the gallery or the file system
- The preview is turned upright automatically using libcamera's sensor
  rotation (the stream's image-orientation tag, or the camera's rotation
  property). If a device reports it wrongly, the rotate button in the header
  bar adds a correction, remembered per camera
- Camera switching

## Build and run with Flatpak

```sh
flatpak install flathub org.gnome.Sdk//51 org.gnome.Platform//51
flatpak-builder --user --install --force-clean _build build-aux/flatpak/io.github.woidboy.Paperlight.yml
flatpak run io.github.woidboy.Paperlight
```

To build an aarch64 bundle for a phone on an x86_64 machine, install
`qemu-user-static` and add `--arch=aarch64`. Then make a single-file bundle:

```sh
flatpak-builder --arch=aarch64 --repo=repo --force-clean _build-arm build-aux/flatpak/io.github.woidboy.Paperlight.yml
flatpak build-bundle --arch=aarch64 --runtime-repo=https://dl.flathub.org/repo/flathub.flatpakrepo \
  repo paperlight-aarch64.flatpak io.github.woidboy.Paperlight
```

The GitHub Actions workflow in `.github/workflows/flatpak.yml` builds the
aarch64 bundle for phones on every pushed branch, on GitHub's native Arm
runner, and uploads it as an artifact.

### What the phone needs

The Flatpak has no device permissions. The host provides the camera:

- PipeWire with its **libcamera plugin**, and WirePlumber with libcamera
  monitoring enabled (postmarketOS phone images do this by default)
- xdg-desktop-portal with the Camera portal

Check that PipeWire sees the libcamera camera:

```sh
pw-cli ls Node | grep -B2 -A8 libcamera
```

If GNOME Snapshot (Flatpak) shows the camera, Paperlight will too. When PipeWire
exposes the same sensor as both libcamera and V4L2 nodes, Paperlight uses the
libcamera ones.

## Develop without Flatpak

Requires Python 3, PyGObject, GTK 4, libadwaita, GStreamer with libcamera's
`libcamerasrc` (or GStreamer's PipeWire plugin for the portal backend), numpy,
OpenCV, pycairo and pypdf; Tesseract for text recognition.

```sh
meson setup _build --prefix="$PWD/_install"
meson install -C _build
XDG_DATA_DIRS="$PWD/_install/share:$XDG_DATA_DIRS" _install/bin/paperlight
```

Without a camera, any GStreamer source can stand in:

```sh
PAPERLIGHT_CAMERA_SRC="filesrc location=page.jpg ! jpegdec ! imagefreeze ! videorate ! capsfilter caps=video/x-raw,framerate=10/1" \
  _install/bin/paperlight
```

Set `PAPERLIGHT_DEBUG=1` to print camera discovery and start-up details,
for example `flatpak run --env=PAPERLIGHT_DEBUG=1 io.github.woidboy.Paperlight`.

Image pipeline tests: `python3 -m pytest tests`

## Layout

| File | Purpose |
| --- | --- |
| `src/paperlight/camera.py` | Camera capture (portal/PipeWire or libcamerasrc), live detection |
| `src/paperlight/portal.py` | Camera portal client |
| `data/models/` | FairScan's detection model as ONNX, with its origin and how to regenerate it |
| `tools/convert_fairscan_model.py` | Converts the model from PyTorch to ONNX |
| `src/paperlight/cropeditor.py` | Corner adjustment widget |
| `src/paperlight/detect.py` | Page detection: FairScan's model plus corner fitting, edge-detection fallback |
| `src/paperlight/process.py` | Perspective correction, aspect ratio recovery, enhancement |
| `src/paperlight/ocr.py` | Text recognition with Tesseract |
| `src/paperlight/pdf.py` | Multi-page PDF writer (cairo images + OCR text layer via pypdf) |
| `src/paperlight/window.py` | Camera and document screens |
| `build-aux/flatpak/` | Flatpak manifest (GNOME 51 runtime, numpy, OpenCV, Tesseract, pypdf) |

## Adding OCR languages

The Flatpak bundles Tesseract's "fast" models. To add one, append its
`.traineddata` file from [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast)
to the `tessdata` module in the manifest (URL pinned to a commit, plus its
sha256). Language names for Preferences are in `src/paperlight/ocr.py`.

## Document detection

Paperlight uses FairScan's document segmentation model by Pierre-Yves Nicolas
(GPL-3.0, [fairscan-segmentation-model](https://github.com/pynicolas/fairscan-segmentation-model)),
converted to ONNX and run with OpenCV, so no extra machine-learning runtime is
needed. The corners are fitted to the detected area the way FairScan does it:
the four dominant sides of its outline are intersected. See `data/models/README.md`.

On the 117 validation photos with reference corners from FairScan's dataset,
all four corners land within 5% of the photo size on 86% of photos, against
13% with the previous edge detection.

## Credits

Paperlight was developed with the help of
[Claude](https://claude.ai), an AI assistant by [Anthropic](https://www.anthropic.com):
from the first version and the Flatpak packaging to the document detection,
text recognition and image filters.

Document detection uses FairScan's segmentation model by Pierre-Yves Nicolas,
and the app is inspired by [FairScan](https://github.com/pynicolas/FairScan).

## License

GPL-3.0-or-later, the same as FairScan. The document detection model and the
corner-fitting approach come from FairScan (GPL-3.0); see above.
