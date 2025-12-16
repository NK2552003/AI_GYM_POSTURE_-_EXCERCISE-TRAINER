import os
import csv
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

CSV_PATH = 'model/exercise_classifier/exercise_keypoints.csv'
OUT_DIR = 'model/exercise_classifier'
MODEL_PATH = os.path.join(OUT_DIR, 'exercise_classifier.h5')
LABELS_PATH = os.path.join(OUT_DIR, 'labels.txt')
TFLITE_PATH = os.path.join(OUT_DIR, 'exercise_classifier.tflite')

os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(CSV_PATH):
    print('No data found. Run collect_pose_data.py to capture samples first.')
    raise SystemExit(1)

# Load CSV
X = []
y = []
with open(CSV_PATH, 'r') as f:
    reader = csv.reader(f)
    for r in reader:
        if not r: continue
        y.append(int(r[0]))
        feats = list(map(float, r[1:]))
        X.append(feats)
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

num_landmarks = X.shape[1] // 2
print(f'Loaded {len(X)} samples, landmarks per sample: {num_landmarks}')

# Make label mapping
labels = sorted(list(map(int, np.unique(y))))
label_to_index = {lab:i for i,lab in enumerate(labels)}
index_to_label = {i:lab for lab,i in label_to_index.items()}
y_idx = np.array([label_to_index[lab] for lab in y], dtype=np.int32)

with open(LABELS_PATH, 'w') as f:
    for i in range(len(labels)):
        f.write(str(labels[i]) + "\n")
print('Labels saved to', LABELS_PATH)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_idx, test_size=0.2, random_state=42, stratify=y_idx)

num_classes = len(labels)

# Build simple model
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(num_landmarks*2,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max', verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=15, verbose=1, restore_best_weights=True)
]

history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=200, batch_size=32, callbacks=callbacks)

print('Saving final model to', MODEL_PATH)
model.save(MODEL_PATH)

# Convert to tflite
print('Converting to TFLite:', TFLITE_PATH)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open(TFLITE_PATH, 'wb') as f:
    f.write(tflite_model)
print('TFLite model saved to', TFLITE_PATH)

print('Training complete. Test accuracy:')
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f'loss={loss:.4f}, acc={acc:.4f}')
