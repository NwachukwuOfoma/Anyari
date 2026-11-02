"""Draws tracked hand skeletons on the most active two hand frame of a generated dataset."""
import argparse
import glob
import os

import av
import cv2
import numpy as np
import pandas as pd

HAND_DIMS = 63
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
SLOT_COLORS = ((80, 200, 80), (80, 160, 255))


def read_frame(video_path, index):
    with av.open(video_path) as container:
        for count, frame in enumerate(container.decode(video=0)):
            if count == index:
                return frame.to_ndarray(format="bgr24")
    raise IndexError(f"Frame {index} not found in {video_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default="./processed_data/anyari_dataset")
    parser.add_argument("--output", default="./demo_output.jpg")
    args = parser.parse_args()

    data = pd.read_parquet(sorted(glob.glob(os.path.join(args.dataset, "data", "*", "*.parquet")))[0])
    states = np.stack(data["observation.state"].to_numpy())
    actions = np.stack(data["action"].to_numpy())
    valid = np.stack(data["observation.hand_valid"].to_numpy()) > 0.5

    activity = np.abs(actions).sum(axis=1)
    both = valid.all(axis=1)
    index = int(np.argmax(np.where(both, activity, -1))) if both.any() else int(np.argmax(activity))

    video = sorted(glob.glob(os.path.join(args.dataset, "videos", "*", "*", "*.mp4")))[0]
    image = read_frame(video, index)
    height, width = image.shape[:2]
    for slot in np.flatnonzero(valid[index]):
        points = states[index, slot * HAND_DIMS : (slot + 1) * HAND_DIMS].reshape(21, 3)
        pixels = [(int(x * width), int(y * height)) for x, y, _ in points]
        for start, end in CONNECTIONS:
            cv2.line(image, pixels[start], pixels[end], SLOT_COLORS[slot], 3, cv2.LINE_AA)
        for pixel in pixels:
            cv2.circle(image, pixel, 5, (40, 40, 230), -1, cv2.LINE_AA)
    cv2.imwrite(args.output, image)
    print(f"Saved frame {index} to {args.output}")


if __name__ == "__main__":
    main()
