import cv2
import mediapipe as mp
import numpy as np
import os
import json

# Initialize MediaPipe Pose
drawing = mp.solutions.drawing_utils
pose = mp.solutions.pose

# List of exercises to detect
EXERCISES = [
    'squat', 'pushup', 'bicep_curl', 'jumping_jack', 'lunge', 'plank', 'shoulder_press', 'situp', 'burpee', 'mountain_climber',
    # Upper-body exercises
    'upright_row', 'push_press', 'lateral_raise', 'arnold_press', 'seated_dumbbell_press', 'face_pull'
]

# Helper functions for angle calculation and repetition counting
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0:
        angle = 360-angle
    return angle

# State for each exercise
class ExerciseCounter:
    def __init__(self, name):
        self.name = name
        self.count = 0
        self.stage = None
        self.prev_detected = False
        # debouncing: number of consecutive frames detection must hold
        self.required_hold_frames = 3
        self._hold_counter = 0

    def update(self, angle, up_thresh, down_thresh):
        if angle > up_thresh:
            self.stage = 'up'
        if angle < down_thresh and self.stage == 'up':
            self.stage = 'down'
            self.count += 1

    def update_bool(self, detected):
        # Debounced increment: require detection to hold for required_hold_frames
        if detected:
            self._hold_counter += 1
            if self._hold_counter >= self.required_hold_frames and not self.prev_detected:
                self.count += 1
                self.prev_detected = True
        else:
            self._hold_counter = 0
            self.prev_detected = False

    def reset(self):
        self.count = 0
        self.stage = None
        self.prev_detected = False
        self._hold_counter = 0

# Initialize counters for each exercise
counters = {
    'squat': ExerciseCounter('squat'),
    'pushup': ExerciseCounter('pushup'),
    'bicep_curl': ExerciseCounter('bicep_curl'),
    'jumping_jack': ExerciseCounter('jumping_jack'),
    'lunge': ExerciseCounter('lunge'),
    'shoulder_press': ExerciseCounter('shoulder_press'),
    'situp': ExerciseCounter('situp'),
    'burpee': ExerciseCounter('burpee'),
    'mountain_climber': ExerciseCounter('mountain_climber'),
    'upright_row': ExerciseCounter('upright_row'),
    'push_press': ExerciseCounter('push_press'),
    'lateral_raise': ExerciseCounter('lateral_raise'),
    'arnold_press': ExerciseCounter('arnold_press'),
    'seated_dumbbell_press': ExerciseCounter('seated_dumbbell_press'),
    'face_pull': ExerciseCounter('face_pull'),
}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('ERROR: Could not open camera. Check camera permissions and index.')

frame_info_printed = False
with pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose_estimator:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print('Ignoring empty camera frame.')
            continue
        # Show raw camera frame for debugging
        cv2.imshow('Raw Camera', frame)
        if not frame_info_printed:
            h, w = frame.shape[:2]
            print(f'Camera frame dimensions: width={w}, height={h}')
            frame_info_printed = True

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose_estimator.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        debug_msg = ''
        # Load calibration thresholds (if present)
        calib_path = 'model/exercise_classifier/calibration.json'
        if os.path.exists(calib_path):
            try:
                with open(calib_path, 'r') as cf:
                    calib = json.load(cf)
            except Exception:
                calib = {}
        else:
            calib = {}

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            try:
                # Example: SQUAT (use hip, knee, ankle)
                hip = [lm[mp.solutions.pose.PoseLandmark.LEFT_HIP.value].x, lm[mp.solutions.pose.PoseLandmark.LEFT_HIP.value].y]
                knee = [lm[mp.solutions.pose.PoseLandmark.LEFT_KNEE.value].x, lm[mp.solutions.pose.PoseLandmark.LEFT_KNEE.value].y]
                ankle = [lm[mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value].x, lm[mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value].y]
                squat_angle = calculate_angle(hip, knee, ankle)
                counters['squat'].update(squat_angle, 160, 90)
                debug_msg += f'Squat angle: {squat_angle:.1f} '
                # Example: BICEP CURL (shoulder, elbow, wrist)
                shoulder = [lm[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value].x, lm[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value].y]
                elbow = [lm[mp.solutions.pose.PoseLandmark.LEFT_ELBOW.value].x, lm[mp.solutions.pose.PoseLandmark.LEFT_ELBOW.value].y]
                wrist = [lm[mp.solutions.pose.PoseLandmark.LEFT_WRIST.value].x, lm[mp.solutions.pose.PoseLandmark.LEFT_WRIST.value].y]
                curl_angle = calculate_angle(shoulder, elbow, wrist)
                counters['bicep_curl'].update(curl_angle, 160, 40)
                debug_msg += f'Curl angle: {curl_angle:.1f} '
                # Example: PUSHUP (shoulder, elbow, wrist)
                pushup_angle = calculate_angle(shoulder, elbow, wrist)
                counters['pushup'].update(pushup_angle, 160, 70)
                debug_msg += f'Pushup angle: {pushup_angle:.1f} '
                # Convert some landmark to pixel coordinates and draw for debugging
                ih, iw = image.shape[:2]
                def to_pixel(p):
                    return int(p.x * iw), int(p.y * ih)

                left_knee_px = to_pixel(lm[mp.solutions.pose.PoseLandmark.LEFT_KNEE.value])
                left_ankle_px = to_pixel(lm[mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value])
                left_shoulder_px = to_pixel(lm[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value])
                cv2.circle(image, left_knee_px, 6, (255, 0, 0), -1)
                cv2.circle(image, left_ankle_px, 6, (0, 255, 0), -1)
                cv2.circle(image, left_shoulder_px, 6, (0, 0, 255), -1)
                debug_msg += f'Knee:{left_knee_px} Ank:{left_ankle_px} Sh:{left_shoulder_px} '
                # Upper body exercise detectors (both sides)
                # Helper to read landmark safely
                def get_landmark(idx):
                    return lm[idx]

                # Common landmarks
                left_sh = get_landmark(mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value)
                right_sh = get_landmark(mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value)
                left_el = get_landmark(mp.solutions.pose.PoseLandmark.LEFT_ELBOW.value)
                right_el = get_landmark(mp.solutions.pose.PoseLandmark.RIGHT_ELBOW.value)
                left_wr = get_landmark(mp.solutions.pose.PoseLandmark.LEFT_WRIST.value)
                right_wr = get_landmark(mp.solutions.pose.PoseLandmark.RIGHT_WRIST.value)
                nose = get_landmark(mp.solutions.pose.PoseLandmark.NOSE.value)

                # Upright row: elbows move above shoulders (y smaller) while hands close to torso (x close to shoulder)
                def detect_upright_row(side='left'):
                    margin_y = calib.get('upright_row_elbow_above_shoulder_margin', 0.03)
                    margin_x = calib.get('upright_row_elbow_x_close_margin', 0.12)
                    if side == 'left':
                        el_y = left_el.y; sh_y = left_sh.y; el_x = left_el.x; sh_x = left_sh.x
                    else:
                        el_y = right_el.y; sh_y = right_sh.y; el_x = right_el.x; sh_x = right_sh.x
                    return (el_y < sh_y - margin_y) and (abs(el_x - sh_x) < margin_x)

                # Push press / seated dumbbell press / arnold: wrist goes above head (wrist y < shoulder y by margin)
                def detect_overhead(side='left'):
                    margin = calib.get('overhead_wrist_above_shoulder_margin', 0.08)
                    if side == 'left':
                        wr_y = left_wr.y; sh_y = left_sh.y
                    else:
                        wr_y = right_wr.y; sh_y = right_sh.y
                    return (wr_y < sh_y - margin)

                # Lateral raise: wrist horizontally away from shoulder and near shoulder height
                def detect_lateral(side='left'):
                    y_tol = calib.get('lateral_y_tol', 0.08)
                    x_sep = calib.get('lateral_x_sep', 0.18)
                    if side == 'left':
                        wr_y = left_wr.y; sh_y = left_sh.y; wr_x = left_wr.x; sh_x = left_sh.x
                    else:
                        wr_y = right_wr.y; sh_y = right_sh.y; wr_x = right_wr.x; sh_x = right_sh.x
                    return (abs(wr_y - sh_y) < y_tol) and (abs(wr_x - sh_x) > x_sep)

                # Face pull: wrist near face level and close to nose x coordinate (pulled towards face)
                def detect_face_pull(side='left'):
                    y_tol = calib.get('face_pull_y_tol', 0.07)
                    x_tol = calib.get('face_pull_x_tol', 0.12)
                    if side == 'left':
                        wr_y = left_wr.y; wr_x = left_wr.x
                    else:
                        wr_y = right_wr.y; wr_x = right_wr.x
                    return (abs(wr_y - nose.y) < y_tol) and (abs(wr_x - nose.x) < x_tol)

                # Update counters for both sides
                counters['upright_row'].update_bool(detect_upright_row('left') or detect_upright_row('right'))
                counters['push_press'].update_bool(detect_overhead('left') or detect_overhead('right'))
                counters['seated_dumbbell_press'].update_bool(detect_overhead('left') or detect_overhead('right'))
                counters['arnold_press'].update_bool(detect_overhead('left') or detect_overhead('right'))
                counters['lateral_raise'].update_bool(detect_lateral('left') or detect_lateral('right'))
                counters['face_pull'].update_bool(detect_face_pull('left') or detect_face_pull('right'))

                # If a trained exercise classifier (Keras) exists, run prediction and display
                try:
                    model_path = 'model/exercise_classifier/exercise_classifier.h5'
                    labels_path = 'model/exercise_classifier/labels.txt'
                    if os.path.exists(model_path) and os.path.exists(labels_path):
                        if 'exercise_model' not in globals():
                            import tensorflow as _tf
                            exercise_model = _tf.keras.models.load_model(model_path)
                            with open(labels_path, 'r') as f:
                                exercise_labels = [line.strip() for line in f.readlines()]
                        feat = []
                        for p in lm:
                            feat.append(p.x)
                            feat.append(p.y)
                        inp = np.array([feat], dtype=np.float32)
                        proba = exercise_model.predict(inp)
                        pred = int(np.argmax(proba))
                        pred_label = exercise_labels[pred]
                        cv2.putText(image, f'Pred: {pred_label}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                except Exception as _e:
                    debug_msg += f' ModelErr:{str(_e)[:80]}'

                drawing.draw_landmarks(image, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
            except Exception as e:
                debug_msg += f'Error in landmark extraction: {e}'
        else:
            debug_msg = 'No pose detected.'
        # Display counts
        y0 = 30
        for i, (name, counter) in enumerate(counters.items()):
            cv2.putText(image, f'{name}: {counter.count}', (10, y0 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        # Show debug message
        cv2.putText(image, debug_msg, (10, y0 + len(counters)*30 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        cv2.imshow('Gym Exercise Counter', image)
        key = cv2.waitKey(5) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('r'):
            # Reset counters
            for c in counters.values():
                c.count = 0
                c.stage = None
            print('Counters reset')
cap.release()
cv2.destroyAllWindows()
