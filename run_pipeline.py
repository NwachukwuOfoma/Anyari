"""Converts demonstration videos into a Hugging Face LeRobot imitation learning dataset."""
import argparse
import os
import re
import shutil
import sys
import traceback
import urllib.request
import warnings

# These must be set before the imports below to quiet MediaPipe and TensorFlow logging
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

import av
import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


# LeRobot checks codec option descriptors that PyAV 18 no longer exposes, so provide them here
class MockOptionType:
    def __init__(self, name):
        self.name = name


class MockOption:
    def __init__(self, name, type_name="INT"):
        self.name = name
        self.type = MockOptionType(type_name)
        self.min = 0
        self.max = 100


av.Option = MockOption
av.option = av
av.option.Option = MockOption
av.codec.codec.Codec.descriptor = type("Descriptor", (object,), {"options": [MockOption("crf"), MockOption("preset")]})
sys.modules["av.option"] = av

import mediapipe as mp
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceDetector,
    FaceDetectorOptions,
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from kinematics import (
    HandSlotTracker,
    compute_actions,
    fill_short_gaps,
    letterbox_geometry,
    resample_indices,
    select_face_regions,
)

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
MODEL_URLS = {
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
}
CAPTION_STOP_WORDS = {"a", "the", "an", "photo", "image", "of", "and", "with", "there", "is", "are", "person", "someone", "man", "woman"}


def ensure_models(models_dir):
    os.makedirs(models_dir, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = os.path.join(models_dir, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
    return {name: os.path.join(models_dir, name) for name in MODEL_URLS}


def read_frames(video_path, crop, max_frames):
    """Yields (bgr_frame, seconds) using real presentation timestamps."""
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        for count, frame in enumerate(container.decode(stream)):
            if count >= max_frames:
                break
            image = frame.to_ndarray(format="bgr24")
            rotation = getattr(frame, "rotation", 0) or 0
            if rotation:
                image = np.rot90(image, k=(rotation % 360) // 90)
            if crop:
                x, y, w, h = crop
                image = image[y : y + h, x : x + w]
            yield image.copy(), float(frame.time)


def fit_frame(frame, width, height):
    new_w, new_h, pad_x, pad_y = letterbox_geometry(frame.shape[1], frame.shape[0], width, height)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return canvas


def caption_task(frame, fallback):
    """Labels the task from one frame with a local BLIP model."""
    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        name = "Salesforce/blip-image-captioning-base"
        processor = BlipProcessor.from_pretrained(name)
        model = BlipForConditionalGeneration.from_pretrained(name)
        inputs = processor(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), return_tensors="pt")
        caption = processor.decode(model.generate(**inputs, max_new_tokens=25)[0], skip_special_tokens=True)
        words = [w for w in re.sub(r"[^a-z0-9\s]", "", caption.lower()).split() if w not in CAPTION_STOP_WORDS]
        return "_".join(words[:5]) or fallback
    except Exception as error:
        print(f"  Could not caption the task ({error}). Using '{fallback}'.")
        return fallback


def detect_faces(frame, face_detector, face_cascade, mp_image, timestamp_ms):
    """Returns candidate face boxes from BlazeFace and from a Haar cascade."""
    neural = [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width, d.bounding_box.height)
              for d in face_detector.detect_for_video(mp_image, timestamp_ms).detections or []]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = [tuple(int(v) for v in box) for box in face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))]
    return neural, cascade


def blur_regions(frame, regions, pad=0.25):
    height, width = frame.shape[:2]
    for (x, y, w, h) in regions:
        x0, y0 = max(0, int(x - w * pad)), max(0, int(y - h * pad))
        x1, y1 = min(width, int(x + w + w * pad)), min(height, int(y + h + h * pad))
        if x1 - x0 > 10 and y1 - y0 > 10:
            kernel = (max(31, (x1 - x0) | 1), max(31, (y1 - y0) | 1))
            frame[y0:y1, x0:x1] = cv2.GaussianBlur(frame[y0:y1, x0:x1], kernel, 45)


def process_video(video_path, models, args):
    source = list(read_frames(video_path, args.crop, args.max_frames))
    if not source:
        return None
    indices = resample_indices([t for _, t in source], args.fps)
    duration = source[-1][1] - source[0][1]
    print(f"  {len(source)} source frames over {duration:.2f}s, resampled to {len(indices)} frames at {args.fps} fps")

    face_detector = FaceDetector.create_from_options(FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=models["blaze_face_short_range.tflite"]),
        running_mode=RunningMode.VIDEO,
        min_detection_confidence=0.5,
    ))
    face_cascade = cv2.CascadeClassifier(models["face.xml"])
    hand_landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=models["hand_landmarker.task"]),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
    ))
    tracker = HandSlotTracker(mirrored_input=args.mirrored)

    frames, states, valid, neural, cascade = [], [], [], [], []
    for k, index in enumerate(tqdm(indices, desc="  Frames", unit="frame", file=sys.stdout)):
        frame = fit_frame(source[index][0], args.width, args.height)
        timestamp_ms = int(round(k / args.fps * 1000))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        faces, haar = detect_faces(frame, face_detector, face_cascade, mp_image, timestamp_ms)
        neural.append(faces)
        cascade.append(haar)
        # Hands are tracked before blurring because only the numbers are kept from this step
        result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
        detections = []
        for landmarks, handedness in zip(result.hand_landmarks or [], result.handedness or []):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32).flatten()
            detections.append((handedness[0].category_name, handedness[0].score, coords))
        state, hand_valid = tracker.update(detections)
        frames.append(frame)
        states.append(state)
        valid.append(hand_valid)

    if args.face_mode == "strict":
        regions = select_face_regions(neural, cascade)
    else:
        # A missed face is worse than a blurred object, so any detection is blurred by default
        regions = [n + c for n, c in zip(neural, cascade)]
    print(f"  Frames with a blurred face: {sum(1 for r in regions if r)} of {len(regions)}")
    for frame, boxes in zip(frames, regions):
        blur_regions(frame, boxes)
    frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]

    face_detector.close()
    hand_landmarker.close()
    return frames, np.stack(states), np.stack(valid)


def parse_crop(text):
    return tuple(int(v) for v in text.split(",")) if text else None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="./raw_data", help="Folder of demonstration videos")
    parser.add_argument("--output", default="./processed_data/anyari_dataset")
    parser.add_argument("--models", default="./models")
    parser.add_argument("--fps", type=int, default=30, help="Output frame rate")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--crop", type=parse_crop, help="Source crop as x,y,w,h in pixels")
    parser.add_argument("--task", help="Task label. Captioned with BLIP when omitted")
    parser.add_argument("--max-gap", type=int, default=5, help="Longest gap in frames to interpolate")
    parser.add_argument("--max-frames", type=int, default=6000, help="Source frames to read per video")
    parser.add_argument("--face-mode", choices=("any", "strict"), default="any", help="any blurs every detection, strict requires both detectors to agree and can miss faces")
    parser.add_argument("--mirrored", action="store_true", help="Video is mirrored, such as a selfie camera")
    return parser.parse_args()


def main():
    args = parse_args()
    videos = sorted(f for f in os.listdir(args.input) if f.lower().endswith(VIDEO_EXTENSIONS)) if os.path.isdir(args.input) else []
    if not videos:
        print(f"No videos found in {args.input}")
        return 1

    if os.path.exists(args.output):
        if not os.path.exists(os.path.join(args.output, "meta", "info.json")):
            print(f"{args.output} exists and is not a dataset. Choose another output folder.")
            return 1
        shutil.rmtree(args.output)

    models = ensure_models(args.models)
    dataset = LeRobotDataset.create(
        repo_id="anyari_dataset",
        fps=args.fps,
        features={
            "observation.image": {"dtype": "video", "shape": [3, args.height, args.width], "names": ["channels", "height", "width"], "video_codec": "mp4"},
            "observation.state": {"dtype": "float32", "shape": [126], "names": ["hand_landmarks"]},
            "observation.hand_valid": {"dtype": "float32", "shape": [2], "names": ["left", "right"]},
            "action": {"dtype": "float32", "shape": [126], "names": ["hand_landmarks"]},
        },
        use_videos=True,
        root=args.output,
    )

    for episode, name in enumerate(videos):
        path = os.path.join(args.input, name)
        print(f"Episode {episode}: {name}")
        processed = process_video(path, models, args)
        if processed is None:
            print("  No frames could be read. Skipping.")
            continue
        frames, states, valid = processed
        task = args.task or caption_task(cv2.cvtColor(frames[len(frames) // 2], cv2.COLOR_RGB2BGR), os.path.splitext(name)[0].lower())
        states, valid = fill_short_gaps(states, valid, max_gap=args.max_gap)
        actions = compute_actions(states, valid)
        print(f"  Task: {task}")
        for t in range(len(frames)):
            dataset.add_frame({
                "observation.image": torch.from_numpy(frames[t]).permute(2, 0, 1),
                "observation.state": torch.from_numpy(states[t]),
                "observation.hand_valid": torch.from_numpy(valid[t].astype(np.float32)),
                "action": torch.from_numpy(actions[t]),
                "task": task,
            })
        dataset.save_episode()

    dataset.finalize()
    images = os.path.join(args.output, "images")
    if os.path.exists(images):
        shutil.rmtree(images)
    print(f"Dataset written to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
