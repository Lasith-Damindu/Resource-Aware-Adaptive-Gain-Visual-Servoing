# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
import cv2
import numpy as np
import pytest
from ra_avs.core.detector import order_corners, projective_centre, TagDetector

needs_gen = pytest.mark.skipif(not hasattr(cv2.aruco, 'generateImageMarker'),
                               reason='OpenCV < 4.7')


def _frame(corners):
    m = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 0, 200)
    img = np.full((480, 640), 255, np.uint8)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [199, 0], [199, 199], [0, 199]]),
                                    np.float32(corners))
    w = cv2.warpPerspective(m, H, (640, 480), borderValue=255)
    return np.minimum(img, w)


def test_order_and_centre():
    c = np.array([[10, 10], [0, 0], [0, 10], [10, 0]], float)
    np.testing.assert_array_equal(order_corners(c), [[0, 0], [10, 0], [10, 10], [0, 10]])
    np.testing.assert_allclose(projective_centre(order_corners(c)), [5, 5])


@needs_gen
def test_roi_tracking_finds_tag_and_follows_it():
    det = TagDetector(use_roi=True)
    base = np.array([[280, 200], [360, 200], [360, 280], [280, 280]], float)
    for k in range(5):
        gt = base + [6 * k, 3 * k]
        c, centre = det.detect(_frame(gt))
        assert c is not None and np.abs(c - gt).max() < 1.5
    assert det.stats['roi_hits'] == 4 and det.stats['full_searches'] == 1
    c, _ = det.detect(np.full((480, 640), 255, np.uint8))
    assert c is None and det.last is None
