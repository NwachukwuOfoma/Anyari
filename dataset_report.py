"""Prints data quality measurements for a generated dataset."""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HAND_DIMS = 63


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default="./processed_data/anyari_dataset")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.dataset, "data", "*", "*.parquet")))
    data = pd.concat(pd.read_parquet(f) for f in files)
    with open(os.path.join(args.dataset, "meta", "info.json")) as f:
        info = json.load(f)
    states = np.stack(data["observation.state"].to_numpy())
    actions = np.stack(data["action"].to_numpy())

    print(f"Episodes: {info['total_episodes']}")
    print(f"Frames: {info['total_frames']} at {info['fps']} fps ({info['total_frames'] / info['fps']:.2f}s)")
    print(f"Frames with an action value above 0.3: {(np.abs(actions) > 0.3).any(axis=1).mean():.2%}")
    print(f"Largest action value: {np.abs(actions).max():.4f}")
    print(f"99th percentile action value: {np.percentile(np.abs(actions), 99):.4f}")

    if "observation.hand_valid" in data:
        valid = np.stack(data["observation.hand_valid"].to_numpy()) > 0.5
        print(f"Frames with no valid hand: {(~valid.any(axis=1)).mean():.2%}")
        print(f"Frames with both hands valid: {valid.all(axis=1).mean():.2%}")
        for slot, name in enumerate(("left", "right")):
            lo = slot * HAND_DIMS
            if valid[:, slot].any():
                wrist_x = states[valid[:, slot], lo].mean()
                print(f"{name.title()} slot: valid {valid[:, slot].mean():.2%}, mean wrist x {wrist_x:.3f}")
            steps = np.abs(actions[:, lo:lo + HAND_DIMS]).max(axis=1)
            print(f"{name.title()} slot frames with a wrist or joint step above 0.1: {(steps > 0.1).mean():.2%}")


if __name__ == "__main__":
    main()
