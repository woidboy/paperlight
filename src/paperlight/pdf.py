# SPDX-License-Identifier: GPL-3.0-or-later
"""Write pages to a PDF with cairo, embedding each page as a JPEG."""

import io

import cairo
import cv2
import numpy as np

A4_W, A4_H = 595.276, 841.89  # points


def page_size_pt(w, h):
    """A4 if the page is roughly A4-shaped, else A4 width at the page's aspect ratio."""
    landscape = w > h
    ratio = max(w, h) / min(w, h)
    a4_ratio = A4_H / A4_W
    if abs(ratio - a4_ratio) / a4_ratio < 0.15:
        return (A4_H, A4_W) if landscape else (A4_W, A4_H)
    if landscape:
        return A4_H, A4_H * h / w
    return A4_W, A4_W * h / w


def _bilevel_surface(img):
    """Pure black-and-white pages are stored losslessly; cairo notices that the
    image only holds black and white and writes it as a 1-bit image."""
    h, w = img.shape
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_RGB24, w)
    buf = np.full((h, stride // 4, 4), 255, np.uint8)
    buf[:, :w, 0] = buf[:, :w, 1] = buf[:, :w, 2] = img
    return cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_RGB24, w, h, stride)


def add_text_layers(pdf_bytes, text_layers):
    """Lay invisible text pages (from OCR) over the image pages.

    `text_layers` has one entry per page: PDF bytes or None. Each text page
    is scaled onto the image page it belongs to.
    """
    from pypdf import PdfReader, PdfWriter, Transformation

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_bytes)))
    for page, layer in zip(writer.pages, text_layers):
        if not layer:
            continue
        text_page = PdfReader(io.BytesIO(layer)).pages[0]
        sx = float(page.mediabox.width) / float(text_page.mediabox.width)
        sy = float(page.mediabox.height) / float(text_page.mediabox.height)
        page.merge_transformed_page(text_page, Transformation().scale(sx, sy))
    writer.compress_identical_objects()  # the OCR font is shared by all pages
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def write_pdf(pages, target=None, title="Scan", quality=85, text_layers=None):
    """Write `pages` (RGB or greyscale numpy arrays) to `target` (path or file).

    `text_layers`, if given, holds an OCR text-layer PDF (or None) per page.
    Returns the PDF as bytes when `target` is None.
    """
    if text_layers and any(text_layers):
        data = add_text_layers(write_pdf(pages, None, title, quality), text_layers)
        if target is None:
            return data
        target.write(data) if hasattr(target, "write") else open(target, "wb").write(data)
        return None
    out = io.BytesIO() if target is None else target
    surface = cairo.PDFSurface(out, A4_W, A4_H)
    surface.set_metadata(cairo.PDF_METADATA_TITLE, title)
    surface.set_metadata(cairo.PDF_METADATA_CREATOR, "Paperlight")
    cr = cairo.Context(surface)
    for img in pages:
        h, w = img.shape[:2]
        pw, ph = page_size_pt(w, h)
        surface.set_size(pw, ph)
        if img.ndim == 2 and not np.any((img != 0) & (img != 255)):
            img_surface = _bilevel_surface(img)
        else:
            enc = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            ok, jpeg = cv2.imencode(".jpg", enc, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            # Cairo embeds the JPEG data as-is; the pixel buffer is only a placeholder.
            img_surface = cairo.ImageSurface(cairo.FORMAT_RGB24, w, h)
            img_surface.set_mime_data(cairo.MIME_TYPE_JPEG, jpeg.tobytes())
        cr.save()
        cr.scale(pw / w, ph / h)
        cr.set_source_surface(img_surface, 0, 0)
        cr.paint()
        cr.restore()
        cr.show_page()
        img_surface.finish()
    surface.finish()
    if target is None:
        return out.getvalue()
    return None
