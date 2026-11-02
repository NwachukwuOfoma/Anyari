import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kinematics import (
    HAND_DIMS,
    HandSlotTracker,
    compute_actions,
    fill_short_gaps,
    letterbox_geometry,
    resample_indices,
    select_face_regions,
)


def hand(x, y=0.5):
    coords = np.zeros(HAND_DIMS, dtype=np.float32)
    coords[0], coords[1] = x, y
    return coords


def states_for(left_x):
    states = np.zeros((len(left_x), 126), dtype=np.float32)
    states[:, 0] = left_x
    return states


def test_letterbox_preserves_aspect_ratio():
    new_w, new_h, pad_x, pad_y = letterbox_geometry(1630, 2168, 1920, 1080)
    assert new_h == 1080
    assert abs(new_w / new_h - 1630 / 2168) < 0.01
    assert pad_y == 0 and pad_x == (1920 - new_w) // 2


def test_resample_places_frames_by_real_time():
    # 40 fps source for 2 seconds resampled to 30 fps keeps the 2 second duration
    timestamps = [i / 40 for i in range(81)]
    indices = resample_indices(timestamps, 30)
    assert len(indices) == 61
    assert indices[0] == 0 and indices[-1] == 80


def test_resample_repeats_frames_across_a_gap():
    assert resample_indices([0.0, 0.1], 30) == [0, 0, 0, 1]


def test_missing_hand_creates_no_false_action():
    states = states_for([0.4, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42])
    valid = np.zeros((10, 2), dtype=bool)
    valid[[0, 1, 9], 0] = True
    filled, filled_valid = fill_short_gaps(states, valid, max_gap=5)
    actions = compute_actions(filled, filled_valid)
    # The 7 frame gap is too long to interpolate, so the pose is held and marked invalid
    assert not filled_valid[5, 0]
    assert filled[5, 0] == states[1, 0]
    assert np.abs(actions).max() == 0


def test_short_gap_is_interpolated():
    states = states_for([0.2, 0.0, 0.0, 0.5])
    valid = np.zeros((4, 2), dtype=bool)
    valid[[0, 3], 0] = True
    filled, filled_valid = fill_short_gaps(states, valid, max_gap=5)
    assert filled_valid[:, 0].all()
    np.testing.assert_allclose(filled[:, 0], [0.2, 0.3, 0.4, 0.5], atol=1e-6)
    np.testing.assert_allclose(compute_actions(filled, filled_valid)[:3, 0], 0.1, atol=1e-6)


def test_hand_never_seen_stays_zero_and_invalid():
    states = states_for([0.2, 0.3])
    valid = np.zeros((2, 2), dtype=bool)
    valid[:, 0] = True
    filled, filled_valid = fill_short_gaps(states, valid)
    assert not filled_valid[:, 1].any()
    assert np.abs(filled[:, HAND_DIMS:]).max() == 0


def test_tracker_ignores_flipped_label_for_nearby_hand():
    tracker = HandSlotTracker()
    first, _ = tracker.update([("Right", 0.9, hand(0.2))])  # not mirrored, so physical left
    assert first[0] == hand(0.2)[0]
    second, valid = tracker.update([("Left", 0.9, hand(0.21))])  # label flips, same hand
    assert valid[0] and not valid[1]
    assert abs(second[0] - 0.21) < 1e-6


def test_tracker_keeps_two_hands_in_their_slots_when_order_swaps():
    tracker = HandSlotTracker()
    tracker.update([("Right", 0.9, hand(0.2)), ("Left", 0.8, hand(0.8))])
    state, valid = tracker.update([("Left", 0.9, hand(0.79)), ("Right", 0.8, hand(0.21))])
    assert valid.all()
    assert abs(state[0] - 0.21) < 1e-6
    assert abs(state[HAND_DIMS] - 0.79) < 1e-6


def test_tracker_uses_label_for_a_distant_new_hand():
    tracker = HandSlotTracker()
    tracker.update([("Right", 0.9, hand(0.1))])
    state, valid = tracker.update([("Left", 0.9, hand(0.9))])
    assert valid[1] and not valid[0]
    assert abs(state[HAND_DIMS] - 0.9) < 1e-6


def test_single_detector_box_is_not_blurred():
    regions = select_face_regions([[(10, 10, 50, 50)]], [[]])
    assert regions == [[]]


def test_agreeing_detectors_confirm_a_face():
    box = (10, 10, 50, 50)
    assert select_face_regions([[box]], [[(12, 12, 50, 50)]]) == [[box]]


def test_confirmed_face_is_followed_when_one_detector_drops_out():
    face = (100, 100, 50, 50)
    later = (108, 100, 50, 50)
    far_object = (500, 500, 50, 50)
    regions = select_face_regions([[face], [], [far_object]], [[face], [later], []], window=2)
    assert later in regions[1]
    assert far_object not in regions[2]


def test_confirmed_face_is_held_through_a_short_gap():
    face = (100, 100, 50, 50)
    regions = select_face_regions([[face], [], []], [[face], [], []], window=5, hold=1)
    assert regions[1] == [face]
    assert regions[2] == []
