# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with: python3 -m pytest tests  (or python3 tests/test_pipeline.py)"""
import os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from paperlight import detect, process, pdf


def synthetic_photo(w=1600, h=1200, seed=1):
    rng = np.random.default_rng(seed)
    page = np.full((1100, 780, 3), 235, np.uint8)
    for i, y in enumerate(range(90, 1000, 38)):
        cv2.putText(page, "Lorem ipsum dolor sit amet %d" % i, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.rectangle(page, (60, 20), (300, 60), (200, 40, 40), -1)  # a red block -> colour page
    bg = (rng.integers(60, 90, (h, w, 3))).astype(np.uint8)
    # Project a 21x29.7 cm page tilted in 3D through a pinhole camera.
    f = 1.2 * w
    rx, ry = np.radians(28), np.radians(-12)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    corners3d = np.array([[-10.5, -14.85, 0], [10.5, -14.85, 0], [10.5, 14.85, 0], [-10.5, 14.85, 0]])
    cam = corners3d @ (Ry @ Rx).T + [0.5, 0.5, 48]
    true = np.stack([f * cam[:, 0] / cam[:, 2] + w / 2, f * cam[:, 1] / cam[:, 2] + h / 2], 1).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.array([[0, 0], [779, 0], [779, 1099], [0, 1099]], np.float32), true)
    warped = cv2.warpPerspective(page, M, (w, h))
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), M, (w, h))
    img = np.where(mask[..., None] > 0, warped, bg)
    xx = np.linspace(0.55, 1.0, w)[None, :, None]  # uneven lighting
    img = (img * xx).astype(np.uint8)
    return img, true / [w, h]


def test_detect_and_process(tmp_path="/tmp"):
    img, true = synthetic_photo()
    q = detect.DocumentDetector().detect(img)
    assert q is not None
    err = np.abs(q - true).max()
    assert err < 0.02, err
    page = process.make_page(img, q)
    assert page.ndim == 3  # colour block detected
    h, w = page.shape[:2]
    assert abs(h / w - 1100 / 780) < 0.08
    # paper should be close to white after enhancement
    assert np.median(page) > 225
    data = pdf.write_pdf([page, process.make_page(img[..., ::-1].copy() * 0 + 200)])
    assert data.startswith(b"%PDF")
    cv2.imwrite(os.path.join(tmp_path, "pl_input.jpg"), img[..., ::-1])
    cv2.imwrite(os.path.join(tmp_path, "pl_page.jpg"), page[..., ::-1])
    open(os.path.join(tmp_path, "pl_test.pdf"), "wb").write(data)
    print("corner error", err, "page", page.shape, "pdf bytes", len(data))


def test_gray_document():
    img, _ = synthetic_photo(seed=2)
    img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    page = process.make_page(img)
    assert page.ndim == 2


def test_filters_and_bilevel_pdf():
    img, true = synthetic_photo()
    warped = process.prepare_page(img, true)
    color, res = process.enhance(warped, "auto")
    assert res == "color" and color.ndim == 3
    gray, res = process.enhance(warped, "gray")
    assert res == "gray" and gray.ndim == 2 and not process.is_bilevel(gray)
    bw, res = process.enhance(warped, "bw")
    assert res == "bw" and process.is_bilevel(bw)
    # Text survives binarisation: a few percent of the page is black.
    assert 0.01 < (bw == 0).mean() < 0.3
    small = pdf.write_pdf([bw])
    big = pdf.write_pdf([gray])
    assert len(small) * 4 < len(big)


def test_orientation_tags():
    from paperlight.orientation import orient, parse_orientation
    assert parse_orientation("rotate-90") == (90, False)
    assert parse_orientation("rotate-0") == (0, False)
    assert parse_orientation("flip-rotate-270") == (270, True)
    assert parse_orientation("bogus") is None
    frame = np.zeros((2, 3, 3), np.uint8)
    frame[0, 0] = 255  # top-left marker
    out = orient(frame, 90)
    assert out.shape == (3, 2, 3) and out[0, 1, 0] == 255  # clockwise: top-left -> top-right


def test_ocr_text_layer():
    import shutil
    import subprocess
    import pytest
    from paperlight import ocr
    if ocr.tesseract_path() is None or "eng" not in ocr.available_languages():
        pytest.skip("Tesseract with English isn't installed")
    img, true = synthetic_photo()
    page = process.make_page(img, true, mode="gray")
    data = pdf.write_pdf([page], text_layers=[ocr.text_layer(page, ["eng"])])
    if shutil.which("pdftotext"):
        text = subprocess.run(["pdftotext", "-", "-"], input=data, capture_output=True).stdout.decode()
        assert "Lorem ipsum dolor sit amet 12" in text


def test_quad_from_contour():
    """Side fitting recovers the corners of a tilted rectangle, even with a cut-off corner."""
    rect = np.array([[200, 100], [900, 160], [860, 1000], [150, 950]], np.int32)
    mask = np.zeros((1100, 1000), np.uint8)
    cv2.fillPoly(mask, [rect], 255)
    cv2.circle(mask, (200, 100), 40, 0, -1)  # a rounded / missing corner
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    quad = detect.quad_from_contour(max(contours, key=cv2.contourArea).reshape(-1, 2))
    assert quad is not None
    err = np.abs(detect.order_corners(quad) - detect.order_corners(rect)).max()
    assert err < 8, err


def test_segmentation_model():
    import pytest
    if detect.find_model() is None:
        pytest.skip("model not available")
    seg = detect.SegmentationDetector(detect.find_model())
    img, true = synthetic_photo()
    # The test page's top-left corner lies just outside the frame: the quick
    # live mode is allowed to be rougher there than the thorough capture mode.
    for thorough, limit in ((False, 0.08), (True, 0.03)):
        q = seg.detect(img, thorough=thorough)
        assert q is not None
        assert np.abs(detect.order_corners(q) - detect.order_corners(true)).max() < limit


def test_bw_settings():
    """Darker gives more black; cleanup removes isolated specks but keeps lines."""
    img, true = synthetic_photo()
    src = process.bw_source(process.prepare_page(img, true))
    light = process.binarize(src, darkness=-1)
    dark = process.binarize(src, darkness=1)
    assert (dark == 0).mean() > (light == 0).mean()
    # A thin line and some specks on white paper.
    paper = np.full((800, 600), 240, np.uint8)
    cv2.line(paper, (50, 400), (550, 400), 40, 1)
    rng = np.random.default_rng(3)
    for x, y in rng.integers(60, 540, (40, 2)):
        if abs(y - 400) > 20:
            paper[y, x] = 60
    kept = process.binarize(paper, cleanup=0.0)
    cleaned = process.binarize(paper, cleanup=1.0)
    row = 800  # the line is at y=400, the image is upscaled 2x
    assert (kept == 0).sum() > (cleaned == 0).sum()
    line = cleaned[row - 6:row + 6, 200:1000]
    assert (line == 0).any(axis=0).mean() > 0.95  # the line stays unbroken


if __name__ == "__main__":
    test_detect_and_process(); test_gray_document(); test_filters_and_bilevel_pdf(); test_orientation_tags(); test_ocr_text_layer(); test_quad_from_contour(); test_segmentation_model(); test_bw_settings(); print("ok")
