import os
import time
import csv
import cv2
import mediapipe as mp
import landmark_utils as u

OUT_DIR = 'model/keypoint_classifier'
CSV_PATH = os.path.join(OUT_DIR, 'keypoint.csv')

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

os.makedirs(OUT_DIR, exist_ok=True)

# Initialize counts per label from file
def load_counts():
    counts = {}
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, 'r') as f:
            for r in csv.reader(f):
                if not r: continue
                label = r[0]
                counts[label] = counts.get(label, 0) + 1
    return counts

counts = load_counts()

print('Collecting hand gesture data. Press and hold a numeric key (0-9) to label frames.')
print('Press r to set label to -1 (no label), ESC to exit.')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('ERROR: Cannot open camera')
    raise SystemExit(1)

with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:
    current_label = -1
    last_save_time = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Draw landmarks for feedback
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        h, w = image.shape[:2]
        # Display current label and counts
        cv2.putText(image, f'Label: {current_label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        y = 60
        for k,v in sorted(counts.items()):
            cv2.putText(image, f'{k}: {v}', (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 1)
            y += 20

        cv2.imshow('Collect Hand Data', image)
        key = cv2.waitKey(10) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('r'):
            current_label = -1
            print('Label set to -1 (no label)')
        elif ord('0') <= key <= ord('9'):
            current_label = key - ord('0')
            print(f'Label set to {current_label}')

        # If a label is set, and there is a hand, save normalized landmarks every 0.15s
        if current_label != -1 and results.multi_hand_landmarks:
            now = time.time()
            if now - last_save_time < 0.15:
                continue
            last_save_time = now
            # only use first detected hand for simplicity
            hand_landmarks = results.multi_hand_landmarks[0]
            landmark_list = u.calc_landmark_list(image, hand_landmarks)
            pre_processed = u.pre_process_landmark(landmark_list)
            with open(CSV_PATH, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([current_label, *pre_processed])
            counts[str(current_label)] = counts.get(str(current_label), 0) + 1
            print(f'Saved sample for label {current_label} (total {counts[str(current_label)]})')

cap.release()
cv2.destroyAllWindows()
print('Done. File:', CSV_PATH)
