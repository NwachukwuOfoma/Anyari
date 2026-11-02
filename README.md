# Anyari

A computer vision ETL demo that converts demonstration video into a [Hugging Face LeRobot](https://github.com/huggingface/lerobot) imitation learning dataset.

This is a demo, not a production system. It has been run on one clip, and no robot policy has been trained on its output.

## What it does

1. Reads each video using real frame timestamps and resamples it to a constant frame rate.
2. Crops if requested, then letterboxes to the output size so proportions are preserved.
3. Tracks up to two hands with MediaPipe. Each hand stays in a fixed left or right slot using its recent position, with handedness labels as a fallback.
4. Interpolates short tracking gaps and holds the last pose over long ones, with a validity flag per hand.
5. Computes actions as `state[t + 1] - state[t]`, set to zero unless the hand is valid in both frames.
6. Blurs faces found by BlazeFace or a Haar cascade.
7. Labels the task with a local BLIP model, unless you pass `--task`.
8. Writes Parquet data and AV1 video in LeRobot format.

## Dataset fields

| Field | Shape | Meaning |
| --- | --- | --- |
| `observation.image` | 3 x height x width | Video frame with faces blurred |
| `observation.state` | 126 | 21 landmarks x (x, y, z) x 2 hands, left then right |
| `observation.hand_valid` | 2 | 1 when that hand was observed or interpolated |
| `action` | 126 | Frame to frame change in state |

Coordinates are MediaPipe values normalized to the frame, and z is relative depth, so this is not metric 3D.

## Running it

```bash
pip install -r requirements.txt
python run_pipeline.py --input ./raw_data --output ./processed_data/anyari_dataset
python dataset_report.py ./processed_data/anyari_dataset
python visualize_demo.py ./processed_data/anyari_dataset
pip install pytest && pytest tests
```

Useful options are `--crop x,y,w,h`, `--width`, `--height`, `--fps`, `--task` and `--mirrored`. See `python run_pipeline.py --help`.

## Data quality fixes, measured

The first version had problems found by measuring its own output. These numbers come from one 28.6 second clip, a screen recording of a first person video. The later run also cropped out the desktop and tracked hands before blurring, so the changes are not all from one fix.

| Measure | Before | After |
| --- | --- | --- |
| Output duration | 37.5s (wrong) | 28.6s (correct) |
| Frames with a false looking action above 0.3 | 19.2% | 0.12% |
| Frames with both hands | 15.4% | 53.9% |
| Frames with no hand | 51.2% | 29.8% |
| 99th percentile action value | 0.669 | 0.049 |

What changed:

- **Missing hands:** they were filled with zeros, which created large false actions when a hand appeared or disappeared.
- **Timing:** the clip averaged about 39 fps with a variable rate but was labeled 30 fps.
- **Proportions:** frames were stretched to 1920 x 1080.
- **Hand slots:** a hand could change slots between frames.
- **Blur before tracking:** false positive face boxes covered hands and hid them from the tracker.

## Known limits

- **Face blurring is best effort and not a privacy guarantee.** On the test clip, small distant faces were missed in 3 of 10 frames I sampled, and cookware was often blurred by mistake. Review output by hand before sharing any dataset. `--face-mode strict` reduces false positives but missed faces in testing.
- **One clip only:** results may not generalize. Hand tracking accuracy was not measured against labeled ground truth.
- **Memory:** frames are held in memory, so long videos need a lot of RAM.
- **Compatibility shim:** `run_pipeline.py` patches PyAV so LeRobot's codec checks work with PyAV 18.

No video or dataset is included in this repository. The code was built with AI coding assistance.
