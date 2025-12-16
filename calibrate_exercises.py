import os
import time
import json
import csv
import cv2
import mediapipe as mp
import numpy as np

OUT_DIR = 'model/exercise_classifier'
CALIB_PATH = os.path.join(OUT_DIR, 'calibration.json')

os.makedirs(OUT_DIR, exist_ok=True)
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

print('Calibration helper for selected exercise thresholds.')
print('You will be guided to collect REST and ACTIVE samples. Move to the REST position, press any key to start sample capture (5s), then move to ACTIVE position and press any key again to capture.')
print('Supported cal types: upright_row, overhead, lateral, face_pull')

exercise = input('Enter exercise to calibrate (upright_row/overhead/lateral/face_pull): ').strip()
if exercise not in ('upright_row', 'overhead', 'lateral', 'face_pull'):
    print('Unsupported exercise')
    raise SystemExit(1)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('ERROR: Cannot open camera')
    raise SystemExit(1)

def capture_samples(duration=4):
    samples = []
    end = time.time() + duration
    with mp_pose.Pose(min_detection_confidence=0.5) as pose:
        while time.time() < end:
            ret, frame = cap.read()
            if not ret:
                continue
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(img)
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                samples.append(lm)
            cv2.imshow('Calibration', frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    return samples

print('Step 1: get REST (neutral) samples. Get into REST position (e.g., arms at sides) and press any key to start a 4s capture...')
input('Press Enter to capture REST samples...')
rest = capture_samples(4)
print(f'Captured {len(rest)} rest frames')

print('Step 2: get ACTIVE samples. Move to ACTIVE position (e.g., arms overhead) and press any key to start a 4s capture...')
input('Press Enter to capture ACTIVE samples...')
active = capture_samples(4)
print(f'Captured {len(active)} active frames')

if len(rest) == 0 or len(active) == 0:
    print('Insufficient samples captured. Try again.')
    raise SystemExit(1)

# Compute metrics depending on exercise
metrics = {}
if exercise == 'upright_row':
    # el_y - sh_y and abs(el_x - sh_x)
    r_y = [r[mp_pose.PoseLandmark.LEFT_ELBOW.value].y - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y for r in rest]
    a_y = [r[mp_pose.PoseLandmark.LEFT_ELBOW.value].y - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y for r in active]
    r_x = [abs(r[mp_pose.PoseLandmark.LEFT_ELBOW.value].x - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x) for r in rest]
    a_x = [abs(r[mp_pose.PoseLandmark.LEFT_ELBOW.value].x - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x) for r in active]
    metrics['upright_row_elbow_above_shoulder_margin'] = (np.mean(r_y) + np.mean(a_y)) / 2 * -1 if np.mean(a_y) < np.mean(r_y) else (np.mean(r_y)+np.mean(a_y))/2
    metrics['upright_row_elbow_x_close_margin'] = (np.mean(r_x) + np.mean(a_x)) / 2

elif exercise == 'overhead':
    # wr_y - sh_y
    r = [r[mp_pose.PoseLandmark.LEFT_WRIST.value].y - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y for r in rest]
    a = [r[mp_pose.PoseLandmark.LEFT_WRIST.value].y - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y for r in active]
    metrics['overhead_wrist_above_shoulder_margin'] = (np.mean(r) + np.mean(a)) / 2 * -1 if np.mean(a) < np.mean(r) else (np.mean(r)+np.mean(a))/2

elif exercise == 'lateral':
    r_y = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].y - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y) for r in rest]
    a_y = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].y - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y) for r in active]
    r_x = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].x - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x) for r in rest]
    a_x = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].x - r[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x) for r in active]
    metrics['lateral_y_tol'] = (np.mean(r_y) + np.mean(a_y)) / 2
    metrics['lateral_x_sep'] = (np.mean(r_x) + np.mean(a_x)) / 2

elif exercise == 'face_pull':
    r_y = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].y - r[mp_pose.PoseLandmark.NOSE.value].y) for r in rest]
    a_y = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].y - r[mp_pose.PoseLandmark.NOSE.value].y) for r in active]
    r_x = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].x - r[mp_pose.PoseLandmark.NOSE.value].x) for r in rest]
    a_x = [abs(r[mp_pose.PoseLandmark.LEFT_WRIST.value].x - r[mp_pose.PoseLandmark.NOSE.value].x) for r in active]
    metrics['face_pull_y_tol'] = (np.mean(r_y) + np.mean(a_y)) / 2
    metrics['face_pull_x_tol'] = (np.mean(r_x) + np.mean(a_x)) / 2

# Save metrics into calibration.json, merge with existing
calib = {}
if os.path.exists(CALIB_PATH):
    try:
        with open(CALIB_PATH, 'r') as f:
            calib = json.load(f)
    except Exception:
        calib = {}
calib.update(metrics)
with open(CALIB_PATH, 'w') as f:
    json.dump(calib, f, indent=2)
print('Calibration saved to', CALIB_PATH)
cap.release()
cv2.destroyAllWindows()
