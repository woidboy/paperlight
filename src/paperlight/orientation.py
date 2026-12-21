# SPDX-License-Identifier: GPL-3.0-or-later
"""Turning camera frames upright (no GStreamer needed, so it's easy to test)."""

import cv2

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
