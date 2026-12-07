"""
Tests for the OpenCV shelf pipeline, using synthetic shelf images so they
run without any real photos or API keys.

Run from retaileye/retaileye:
    python -m pytest tests -q
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cv_pipeline import process_shelf_image  # noqa: E402

SHELF_EDGES_Y = [60, 260, 460, 660]  # 4 shelf edges -> 3 shelves
SLOT_X0, SLOT_PITCH, PRODUCT_W = 20, 140, 110


def make_shelf_image(missing):
    """Dark back wall, light shelf edges, 9 coloured products per shelf.

    `missing` is a set of (shelf_index, slot_index) pairs left empty.
    """
    img = np.full((720, 1280, 3), 40, np.uint8)
    for y in SHELF_EDGES_Y:
        cv2.rectangle(img, (0, y), (1279, y + 8), (200, 200, 200), -1)
    rng = np.random.default_rng(0)
    for shelf in range(3):
        top, bottom = SHELF_EDGES_Y[shelf] + 25, SHELF_EDGES_Y[shelf + 1] - 5
        for slot in range(9):
            if (shelf, slot) in missing:
                continue
            x = SLOT_X0 + slot * SLOT_PITCH
            color = tuple(int(c) for c in rng.integers(150, 255, 3))
            cv2.rectangle(img, (x, top), (x + PRODUCT_W, bottom), color, -1)
    return img


def slot_center_cm(slot, cm_per_px=0.1):
    return (SLOT_X0 + slot * SLOT_PITCH + PRODUCT_W / 2) * cm_per_px


def test_finds_each_missing_product_and_nothing_else():
    missing = {(0, 4), (1, 2), (2, 6)}
    result = process_shelf_image(make_shelf_image(missing), planogram_db={})

    assert result["shelf_count"] == 3
    found = sorted((g["shelf_level"], round(g["x_position_cm"])) for g in result["gaps"])
    expected = sorted((shelf, round(slot_center_cm(slot))) for shelf, slot in missing)
    assert len(found) == len(expected)
    for (f_shelf, f_x), (e_shelf, e_x) in zip(found, expected):
        assert f_shelf == e_shelf
        assert abs(f_x - e_x) <= 2  # within 2 cm


def test_full_shelf_has_no_gaps():
    result = process_shelf_image(make_shelf_image(missing=set()), planogram_db={})
    assert result["gaps"] == []


def test_image_without_shelves_does_not_crash():
    blank = np.full((480, 640, 3), 128, np.uint8)
    result = process_shelf_image(blank, planogram_db={})
    assert result["gaps"] == []
    assert result["annotated_frame"].shape == (720, 1280, 3)
