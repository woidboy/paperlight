# SPDX-License-Identifier: GPL-3.0-or-later
"""Text recognition with Tesseract.

Each page gets an invisible text layer: Tesseract writes a text-only PDF
page (glyphs placed exactly over the words, but not drawn), which is then
laid over the page image. The PDF looks the same, but its text can be
searched, selected and copied.
"""

import locale
import os
import shutil
import subprocess
import tempfile

import cv2

# ISO 639-1 (from the locale) -> Tesseract language code
_LOCALE_TO_TESS = {
    "en": "eng", "de": "deu", "fr": "fra", "es": "spa", "it": "ita", "nl": "nld", "pt": "por",
    "da": "dan", "sv": "swe", "nb": "nor", "nn": "nor", "no": "nor", "fi": "fin", "is": "isl",
    "pl": "pol", "cs": "ces", "sk": "slk", "hu": "hun", "ro": "ron", "ru": "rus", "uk": "ukr",
    "el": "ell", "tr": "tur", "ca": "cat",
}

LANGUAGE_NAMES = {
    "eng": "English", "deu": "German", "fra": "French", "spa": "Spanish", "ita": "Italian",
    "nld": "Dutch", "por": "Portuguese", "dan": "Danish", "swe": "Swedish", "nor": "Norwegian",
    "fin": "Finnish", "isl": "Icelandic", "pol": "Polish", "ces": "Czech", "slk": "Slovak",
    "hun": "Hungarian", "ron": "Romanian", "rus": "Russian", "ukr": "Ukrainian", "ell": "Greek",
    "tur": "Turkish", "cat": "Catalan",
}


def tesseract_path():
    return shutil.which("tesseract")


def available_languages():
    """Installed Tesseract languages (without the orientation model)."""
    exe = tesseract_path()
    if exe is None:
        return []
    try:
        out = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    langs = [line.strip() for line in out.splitlines()[1:] if line.strip()]
    return sorted((lang for lang in langs if lang not in ("osd", "equ")),
                  key=lambda lang: LANGUAGE_NAMES.get(lang, lang))


def default_languages(available):
    """The system language plus English, when installed."""
    wanted = []
    try:
        code = (locale.getlocale()[0] or os.environ.get("LANG", "")).split("_")[0].lower()
    except ValueError:
        code = ""
    if _LOCALE_TO_TESS.get(code) in available:
        wanted.append(_LOCALE_TO_TESS[code])
    if "eng" in available and "eng" not in wanted:
        wanted.append("eng")
    return wanted or available[:1]


def text_layer(image, languages, timeout=300):
    """Return a one-page PDF (bytes) holding only the invisible text of `image`.

    `image` is the finished page (RGB or greyscale numpy array).
    """
    exe = tesseract_path()
    if exe is None:
        raise RuntimeError("Tesseract isn't installed")
    with tempfile.TemporaryDirectory(prefix="paperlight-ocr-") as tmp:
        src = os.path.join(tmp, "page.png")
        enc = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(src, enc, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        base = os.path.join(tmp, "text")
        env = dict(os.environ, OMP_THREAD_LIMIT="1")
        cmd = [exe, src, base, "-l", "+".join(languages), "--psm", "1", "--dpi", "300",
               "-c", "textonly_pdf=1", "pdf"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if proc.returncode != 0 or not os.path.exists(base + ".pdf"):
            raise RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "Tesseract failed")
        with open(base + ".pdf", "rb") as f:
            return f.read()
