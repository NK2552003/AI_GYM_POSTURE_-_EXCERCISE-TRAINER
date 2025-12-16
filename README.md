# hand gesture recognition with OpenCV and MediaPipe

This is a simple example of how landmarks identified by mediapipe can be used as training data for gesture recognition.

For a full guide on data collection (how to record hand and pose samples, file formats, and tips) see `DATA_COLLECTION.md`.

## Usage

Run `python train.py`, you will see webcam input being displayed.
If you press any key between 0 and 9 (and keep it pressed) you will generate training data for a hand post labeled with the number you are pressing.
Eg. do an "OK" hand in front of the webcam and press 0, move your hand around to generate diversified training data, release the number key)

Repeate the process for other gestures. In my example I generated data for Open hand (0), Thumb Up (1), OK (2) and Peace (3).

You then run the classify_gestures.ipynb notebook with jupyter notebooks.
It will create and train a small neural network. Default is 4 classes but you can change that (but make sure to provide training data as well in the step above).

Once you are done with generating training data and creating the classifier, you can test it with detect_gesture.py , the prediction will be dislayed in the top left corner.

## Exercise classifier (pose-based)

I added scripts to capture pose data (MediaPipe Pose), train an exercise classifier, and calibrate thresholds for counting:

- `collect_pose_data.py` — capture pose landmarks and save to `model/exercise_classifier/exercise_keypoints.csv`. Run `python collect_pose_data.py`, press and hold a numeric key (0-9) to label frames.
- `train_exercises.py` — trains a Keras MLP on collected pose CSV and saves model to `model/exercise_classifier/exercise_classifier.h5` and `exercise_classifier.tflite`.
- `calibrate_exercises.py` — helper to capture REST and ACTIVE pose samples and auto-generate `model/exercise_classifier/calibration.json` used by the real-time detector.

After training, run `python detect_gesture.py` and the predictor will display `Pred: <label>` when it finds a confident match. The detector also contains heuristic detectors and debounced counters for exercises like squats, push presses, upright rows, lateral raises, face pulls, etc.

Happy training.

# Recognition

Utility functions for landmark processing for csv storage and baseline for deep learning model taken from [Nikita Kiselov](https://github.com/kinivi) in [this repo](https://github.com/kinivi/hand-gesture-recognition-mediapipe) in turn translated from [this repo by Kazuhito Takahashi](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe)
