"""
Tests for the detection pipeline's subject fallbacks (SceneCropper):
faces / people -> other detected objects -> saliency blobs -> centre crop.

A fake saliency detector replaces UNISAL, so these run without the model.
"""

import numpy as np

from pyautoflip.cropping.scene_cropper import SceneCropper, saliency_blobs

FRAME_W, FRAME_H = 1920, 1080
WIN_W = 606  # 9:16 window for a 1920x1080 frame (even width)
CENTRE_X = (FRAME_W - WIN_W) // 2


class FakeSaliency:
    """Returns pre-made saliency maps, one per call, in order."""

    def __init__(self, maps):
        self.maps = list(maps)

    def detect(self, frame, return_map=True):
        return {"saliency_map": self.maps.pop(0)}


class FailingSaliency:
    def detect(self, frame, return_map=True):
        raise RuntimeError("model missing")


def blob_map(blobs, w=640, h=360):
    """Saliency map with rectangular blobs: (cx, cy, half_w, half_h, value), normalised centres."""
    m = np.zeros((h, w), np.float32)
    for cx, cy, hw, hh, v in blobs:
        x0, x1 = int((cx - hw) * w), int((cx + hw) * w)
        y0, y1 = int((cy - hh) * h), int((cy + hh) * h)
        m[y0:y1, x0:x1] = v
    return m / m.max()


def run_scene(face_dets, object_dets, saliency=None, n_keys=3):
    """Run a scene of n_keys key frames; returns window x per key frame and the cropper."""
    keys = {i * 30: np.zeros((FRAME_H, FRAME_W, 3), np.uint8) for i in range(n_keys)}
    sc = SceneCropper(target_aspect_ratio=9 / 16)
    if saliency is not None:
        sc._saliency_detector = saliency
    windows = sc.process_scene(
        keys,
        {k: face_dets.get(k, []) for k in keys},
        {k: object_dets.get(k, []) for k in keys},
        frame_count=n_keys * 30,
    )
    key_xs = [round(windows[k][0] * FRAME_W) for k in keys]
    return key_xs, sc


def obj(cls, x, y=0.4, w=0.1, h=0.2, score=0.9):
    return {"x": x, "y": y, "width": w, "height": h, "class": cls, "score": score}


def centre_of(x):
    return x + WIN_W / 2


# --------------------------------------------------------------- fallback order


def test_people_are_used_when_present():
    person = obj("person", 0.05, w=0.1, h=0.6)
    xs, sc = run_scene({}, {0: [person], 30: [obj("dog", 0.7)], 60: []})
    assert xs[0] == 0  # framed the person on the left, not the dog
    assert all(d["class"] in ("person", "dog") for d in sc.scene_subjects[30])


def test_other_objects_used_when_no_face_or_person():
    dog = obj("dog", 0.70)  # centre at 0.75 * 1920 = 1440
    xs, sc = run_scene({}, {0: [dog], 30: [dog], 60: [dog]}, saliency=FailingSaliency())
    assert all(abs(centre_of(x) - 1440) <= 2 for x in xs)
    assert all(d["class"] == "dog" for d in sc.scene_subjects[0])


def test_huge_background_object_is_ignored_and_saliency_used():
    table = obj("dining table", 0.0, y=0.2, w=1.0, h=0.8)  # 80% of the frame
    m = blob_map([(0.8, 0.5, 0.03, 0.05, 1.0)])
    xs, sc = run_scene({}, {k: [table] for k in (0, 30, 60)}, saliency=FakeSaliency([m] * 3))
    assert all(d["class"] == "saliency" for d in sc.scene_subjects[0])
    assert all(abs(centre_of(x) - 0.8 * FRAME_W) <= 25 for x in xs)


def test_saliency_used_when_nothing_detected():
    m = blob_map([(0.2, 0.5, 0.03, 0.05, 1.0)])
    xs, sc = run_scene({}, {}, saliency=FakeSaliency([m] * 3))
    assert all(abs(centre_of(x) - 0.2 * FRAME_W) <= 25 for x in xs)


def test_centre_crop_when_saliency_fails():
    xs, _ = run_scene({}, {}, saliency=FailingSaliency())
    assert xs == [CENTRE_X] * 3


# ------------------------------------------------------------- saliency blobs


def test_two_regions_give_two_blobs_not_one_spanning_box():
    m = blob_map([(0.15, 0.5, 0.04, 0.06, 1.0), (0.85, 0.5, 0.04, 0.06, 0.8)])
    blobs = saliency_blobs(m)
    assert len(blobs) == 2
    for b in blobs:
        assert b["width"] < 0.2  # each box covers one region only
    assert blobs[0]["priority"] > blobs[1]["priority"]
    assert abs(sum(b["priority"] for b in blobs) - 1.0) < 1e-6


def test_noise_specks_and_weak_blobs_are_dropped():
    m = blob_map(
        [
            (0.5, 0.5, 0.05, 0.08, 1.0),  # main blob
            (0.1, 0.1, 0.002, 0.003, 0.9),  # speck, far below the minimum area
            (0.9, 0.9, 0.01, 0.01, 0.35),  # weak: tiny share of the total saliency
        ]
    )
    blobs = saliency_blobs(m)
    assert len(blobs) == 1
    assert abs(blobs[0]["x"] + blobs[0]["width"] / 2 - 0.5) < 0.02


def test_strongest_blob_is_kept_even_if_small():
    m = blob_map([(0.3, 0.3, 0.003, 0.004, 1.0)])
    assert len(saliency_blobs(m)) == 1


def test_at_most_three_blobs():
    m = blob_map([(0.1 + 0.2 * i, 0.5, 0.03, 0.05, 1.0) for i in range(5)])
    assert len(saliency_blobs(m)) == 3


# --------------------------------------------------------- saliency stability


def test_saliency_stays_on_current_region_unless_another_is_clearly_stronger():
    left, right = (0.2, 0.5), (0.8, 0.5)
    maps = [
        blob_map([(*left, 0.04, 0.06, 1.0), (*right, 0.04, 0.06, 0.5)]),  # left wins
        blob_map([(*left, 0.04, 0.06, 0.9), (*right, 0.04, 0.06, 1.0)]),  # right only ~10% stronger
        blob_map([(*left, 0.04, 0.06, 0.35), (*right, 0.04, 0.06, 1.0)]),  # right clearly stronger
    ]
    xs, _ = run_scene({}, {}, saliency=FakeSaliency(maps))
    left_x, right_x = 0.2 * FRAME_W, 0.8 * FRAME_W
    assert abs(centre_of(xs[0]) - left_x) <= 25
    assert abs(centre_of(xs[1]) - left_x) <= 25  # did not flip
    assert abs(centre_of(xs[2]) - right_x) <= 25  # switched once clearly stronger


def test_wide_blob_centres_on_its_saliency_peak():
    # A band wider than the window, much brighter at its right end
    m = np.zeros((360, 640), np.float32)
    m[150:210, 64:576] = 0.4
    m[150:210, 480:560] = 1.0
    blobs = saliency_blobs(m)
    assert len(blobs) == 1 and blobs[0]["width"] * FRAME_W > WIN_W
    xs, _ = run_scene({}, {}, saliency=FakeSaliency([m] * 3))
    fx, _, fw, _ = blobs[0]["focus"]
    assert abs(centre_of(xs[0]) - (fx + fw / 2) * FRAME_W) <= 25


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
