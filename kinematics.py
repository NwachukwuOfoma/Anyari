"""Pure NumPy logic for turning per frame hand detections into states and actions.

State layout: 126 values. Slot 0 (left hand) is indices 0-62, slot 1 (right hand) is 63-125.
Each slot holds 21 landmarks of (x, y, z).
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np

HAND_DIMS = 63
STATE_DIMS = HAND_DIMS * 2
SLOTS = {"Left": 0, "Right": 1}


def letterbox_geometry(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Tuple[int, int, int, int]:
    """Returns (new_w, new_h, pad_x, pad_y) that fits the source in the target without distortion."""
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = min(dst_w, int(round(src_w * scale)))
    new_h = min(dst_h, int(round(src_h * scale)))
    return new_w, new_h, (dst_w - new_w) // 2, (dst_h - new_h) // 2


def resample_indices(timestamps: Sequence[float], fps: float) -> List[int]:
    """For each output tick at `fps`, the index of the latest source frame at or before it.

    Screen recordings and phone video often have a variable frame rate, so frames must be
    placed by their real timestamps instead of assuming a constant rate.
    """
    if len(timestamps) == 0:
        return []
    start = timestamps[0]
    duration = timestamps[-1] - start
    count = int(np.floor(duration * fps + 1e-9)) + 1
    ticks = start + np.arange(count) / fps
    return (np.searchsorted(np.asarray(timestamps), ticks + 1e-9, side="right") - 1).tolist()


class HandSlotTracker:
    """Keeps each physical hand in the same slot across frames.

    Nearby detections follow the hand last seen in a slot. Handedness labels only decide
    when no recent position is available, because they can flip from frame to frame.
    """

    def __init__(self, mirrored_input: bool = False, max_age: int = 15, max_distance: float = 0.25):
        self.mirrored_input = mirrored_input
        self.max_age = max_age
        self.max_distance = max_distance
        self.last_wrist: List[Optional[np.ndarray]] = [None, None]
        self.age = [10 ** 9, 10 ** 9]

    def _label_slot(self, label: str) -> int:
        slot = SLOTS.get(label, 0)
        # MediaPipe assumes a mirrored image. A first person camera is not mirrored.
        return slot if self.mirrored_input else 1 - slot

    def _distance(self, wrist: np.ndarray, slot: int) -> float:
        if self.last_wrist[slot] is None or self.age[slot] > self.max_age:
            return float("inf")
        return float(np.linalg.norm(wrist - self.last_wrist[slot]))

    def _assign(self, detections: Sequence[Tuple[str, float, np.ndarray]]) -> List[Optional[int]]:
        wrists = [coords[:2] for _, _, coords in detections]
        slots = [self._label_slot(label) for label, _, _ in detections]
        if len(detections) == 1:
            near = [self._distance(wrists[0], s) for s in (0, 1)]
            best = int(np.argmin(near))
            if near[best] <= self.max_distance:
                return [best]
            return slots
        same = self._distance(wrists[0], 0) + self._distance(wrists[1], 1)
        swapped = self._distance(wrists[0], 1) + self._distance(wrists[1], 0)
        if np.isfinite(min(same, swapped)):
            return [0, 1] if same <= swapped else [1, 0]
        if slots[0] != slots[1]:
            return slots
        # Both labels agree and there is no history: split them by image position
        return [0, 1] if wrists[0][0] <= wrists[1][0] else [1, 0]

    def update(self, detections: Sequence[Tuple[str, float, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        """Takes up to two (label, score, coords) detections. Returns (state, valid)."""
        state = np.zeros(STATE_DIMS, dtype=np.float32)
        valid = np.zeros(2, dtype=bool)
        detections = sorted(detections, key=lambda d: -d[1])[:2]
        self.age = [a + 1 for a in self.age]
        if detections:
            for (_, _, coords), slot in zip(detections, self._assign(detections)):
                state[slot * HAND_DIMS : (slot + 1) * HAND_DIMS] = coords
                valid[slot] = True
                self.last_wrist[slot] = np.asarray(coords[:2])
                self.age[slot] = 0
        return state, valid


def fill_short_gaps(states: np.ndarray, valid: np.ndarray, max_gap: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolates gaps of up to `max_gap` frames, then holds the nearest pose over longer gaps.

    Holding a pose keeps missing hands out of the data as false zeros. Frames that were not
    observed or interpolated stay marked invalid so training can mask them.
    """
    states = states.copy()
    valid = valid.copy()
    n = len(states)
    for slot in range(2):
        lo, hi = slot * HAND_DIMS, (slot + 1) * HAND_DIMS
        seen = np.flatnonzero(valid[:, slot])
        if len(seen) == 0:
            continue
        for a, b in zip(seen[:-1], seen[1:]):
            gap = b - a - 1
            if gap == 0:
                continue
            if gap <= max_gap:
                for t in range(a + 1, b):
                    w = (t - a) / (b - a)
                    states[t, lo:hi] = (1 - w) * states[a, lo:hi] + w * states[b, lo:hi]
                valid[a + 1 : b, slot] = True
            else:
                states[a + 1 : b, lo:hi] = states[a, lo:hi]
        states[: seen[0], lo:hi] = states[seen[0], lo:hi]
        states[seen[-1] + 1 : n, lo:hi] = states[seen[-1], lo:hi]
    return states, valid


def compute_actions(states: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """action[t] = state[t + 1] - state[t], and zero unless the hand is valid at both frames."""
    actions = np.zeros_like(states)
    for slot in range(2):
        lo, hi = slot * HAND_DIMS, (slot + 1) * HAND_DIMS
        both = valid[:-1, slot] & valid[1:, slot]
        actions[:-1, lo:hi][both] = states[1:, lo:hi][both] - states[:-1, lo:hi][both]
    return actions


def _overlap(a, b) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def _near(a, b) -> bool:
    ax, ay = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx, by = b[0] + b[2] / 2, b[1] + b[3] / 2
    return np.hypot(ax - bx, ay - by) <= max(b[2], b[3])


def select_face_regions(neural, cascade, window: int = 30, hold: int = 5, min_overlap: float = 0.1):
    """Chooses which face boxes to blur in each frame.

    A face is confirmed when both detectors overlap in a frame, which rejects most false
    positives on objects. Within `window` frames of a confirmed face, a nearby box from either
    detector is kept, and the confirmed box itself is held for `hold` frames if neither fires.
    """
    n = len(neural)
    confirmed = [[a for a in neural[t] if any(_overlap(a, b) >= min_overlap for b in cascade[t])] for t in range(n)]
    regions = [list(boxes) for boxes in confirmed]
    for t, boxes in enumerate(confirmed):
        for box in boxes:
            for other in range(max(0, t - window), min(n, t + window + 1)):
                if other == t:
                    continue
                nearby = [c for c in neural[other] + cascade[other] if _near(c, box)]
                for candidate in nearby:
                    if candidate not in regions[other]:
                        regions[other].append(candidate)
                if not nearby and abs(other - t) <= hold and not regions[other]:
                    regions[other].append(box)
    return regions
