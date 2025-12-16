# Data Collection Guide ✅

This document explains how to collect hand-gesture and pose data for this repository and includes a small example script and a sample CSV showing the expected format.

---

## Requirements 🔧

- Python 3.8+ on macOS / Linux / Windows
- Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Collecting Hand Gesture Data (MediaPipe Hands) ✋

There are two ways to collect hand gesture data:

1. Use the existing interactive recorder in `train.py` (recommended)
2. Use the included sample script `collect_hand_data.py` (simpler, minimal)

### Quick steps (using `train.py`)

- Run: `python train.py`
- Controls:
  - Hold a numeric key `0`–`9` to label the current frames with that class.
  - Press `r` to set label to `-1` (no label; stops saving).
  - Press `ESC` to exit.
- Output file: `model/keypoint_classifier/keypoint.csv`
  - Each CSV row format: `label, l1_x_norm, l1_y_norm, l2_x_norm, l2_y_norm, ..., ln_x_norm, ln_y_norm`
  - For 21 hand landmarks the row contains 1 label + 42 normalized floats.

### Using the example script `collect_hand_data.py`

- Run: `python collect_hand_data.py`
- Same controls as above. The script saves samples at a fixed sampling interval to avoid duplicates.

### Tips for good hand data

- Capture a diverse set of poses, scales and orientations.
- Use different backgrounds and lighting conditions.
- Capture multiple people / hands if applicable.
- Aim for several hundred samples per class for a simple MLP classifier.

---

## Collecting Pose/Exercise Data (MediaPipe Pose) 🏋️‍♂️

This repository includes `collect_pose_data.py` to capture pose landmarks used by the exercise classifier.

- Run: `python collect_pose_data.py`
- Controls:
  - Hold numeric keys `0`–`9` to label frames.
  - Press `r` to set label to `-1` (no label).
  - Press `ESC` to exit.
- Output file: `model/exercise_classifier/exercise_keypoints.csv`
  - Each CSV row format: `label, p1_x, p1_y, p2_x, p2_y, ...` (MediaPipe Pose provides normalized x/y in [0,1])

---

## How to use the collected data ▶️

- Hand gestures: Open and run `classify_gestures.ipynb` to build and evaluate a classifier using `model/keypoint_classifier/keypoint.csv`.
- Exercises: Run `python train_exercises.py` to train the exercise classifier using `model/exercise_classifier/exercise_keypoints.csv`.

---

## Sample CSV rows (hand keypoint format) 📄

Below are example rows (label + 42 normalized floats for 21 landmarks). These are only to show the format.

```
0,0.0,0.0,0.01,-0.02,0.03,-0.04,... (42 floats total)
1,0.1,0.0,-0.02,0.02,0.05,-0.01,...
2,-0.12,0.08,0.02,-0.1,0.04,0.03,...
```

(Use your data collection script to generate real values.)

---

## Troubleshooting & Tips 💡

- Camera not opening?
  - Ensure another app isn't using the webcam.
  - Try `cap = cv2.VideoCapture(0)` with a different index (0,1,2).
- CSV file not updating?
  - Verify you are holding a numeric key while the landmarks appear in the camera feed.
  - Check that `model/keypoint_classifier` exists and is writable.

---

If you'd like, I can also add automated helpers to visualize dataset balance and sample frames from a CSV—tell me if you'd like that next. ✨
