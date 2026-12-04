# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
AprilTag (tag36h11) detection with region-of-interest tracking, OpenCV only.

The previous frame's corners predict where the tag is; only a padded crop
around that prediction is searched. The full frame is searched when the tag
was not seen in the previous frame or the crop search fails. No extra
dependency beyond OpenCV's ``aruco`` module (OpenCV >= 4.7 API, with a 4.6
fallback).
"""
from __future__ import annotations

import cv2
import numpy as np


def order_corners(c):
    """Order 4 image points as top-left, top-right, bottom-right, bottom-left."""
    c = np.asarray(c, np.float64).reshape(4, 2)
    s, d = c.sum(1), c[:, 1] - c[:, 0]
    return np.stack([c[s.argmin()], c[d.argmin()], c[s.argmax()], c[d.argmax()]])


def projective_centre(c):
    """Intersection of the diagonals: the exact image of the tag centre under perspective."""
    p1, p2, p3, p4 = (np.append(c[i], 1.0) for i in range(4))
    x = np.cross(np.cross(p1, p3), np.cross(p2, p4))
    return x[:2] / x[2] if abs(x[2]) > 1e-12 else c.mean(0)


class TagDetector:
    def __init__(self, tag_id: int = 0, use_roi: bool = True, pad: float = 0.75,
                 min_pad_px: int = 24, refine: bool = True):
        self.tag_id = tag_id
        self.use_roi = use_roi
        self.pad, self.min_pad = pad, min_pad_px
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        if hasattr(cv2.aruco, 'DetectorParameters_create'):      # OpenCV <= 4.6
            params = cv2.aruco.DetectorParameters_create()
        else:
            params = cv2.aruco.DetectorParameters()
        if refine:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.params = params
        self.full_rate = params.minMarkerPerimeterRate
        if hasattr(cv2.aruco, 'ArucoDetector'):
            self._det = cv2.aruco.ArucoDetector(dictionary, params)
            self._detect = self._det.detectMarkers
        else:
            self._det = None
            self._detect = lambda img: cv2.aruco.detectMarkers(img, dictionary,
                                                               parameters=self.params)
        self.last = None
        self.stats = {'frames': 0, 'roi_hits': 0, 'full_searches': 0, 'found': 0}

    def reset(self):
        self.last = None

    def _set_min_perimeter_rate(self, rate):
        if self.params.minMarkerPerimeterRate != rate:
            self.params.minMarkerPerimeterRate = rate
            if self._det is not None:
                self._det.setDetectorParameters(self.params)

    def _find(self, gray, off=(0, 0), min_perimeter_px=None):
        # OpenCV's size threshold is relative to the image; on a small crop that admits
        # tiny noise contours, so the crop search uses an absolute threshold instead.
        if min_perimeter_px is None:
            self._set_min_perimeter_rate(self.full_rate)
        else:
            self._set_min_perimeter_rate(min(min_perimeter_px / max(gray.shape), 4.0))
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return None
        for c, i in zip(corners, ids.ravel()):
            if int(i) == self.tag_id:
                return order_corners(c.reshape(4, 2) + off)
        return None

    def detect(self, image):
        """Return ``(corners (4, 2), centre (2,))`` in full-image pixels or ``(None, None)``."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.stats['frames'] += 1
        found = None
        if self.use_roi and self.last is not None:
            lo, hi = self.last.min(0), self.last.max(0)
            m = np.maximum(self.pad * (hi - lo).max(), self.min_pad)
            h, w = gray.shape
            x0, y0 = int(max(lo[0] - m, 0)), int(max(lo[1] - m, 0))
            x1, y1 = int(min(hi[0] + m, w)), int(min(hi[1] + m, h))
            if x1 - x0 > 16 and y1 - y0 > 16:
                perim = np.linalg.norm(self.last - np.roll(self.last, -1, 0), axis=1).sum()
                found = self._find(gray[y0:y1, x0:x1], (x0, y0),
                                   min_perimeter_px=max(20.0, 0.5 * perim))
                self.stats['roi_hits'] += found is not None
        if found is None:
            self.stats['full_searches'] += 1
            found = self._find(gray)
        self.last = found
        if found is None:
            return None, None
        self.stats['found'] += 1
        return found, projective_centre(found)
