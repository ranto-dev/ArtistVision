import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import pickle
from mtcnn.mtcnn import MTCNN
from sklearn.preprocessing import Normalizer
from scipy.spatial.distance import euclidean

import keras
from keras.models import load_model

# 🔴 Autoriser Lambda layers
keras.config.enable_unsafe_deserialization()

# Chargements
model = load_model("facenet_keras.h5")
detector = MTCNN()
l2_normalizer = Normalizer("l2")

with open("embeddings.pkl", "rb") as f:
    X_known, y_known = pickle.load(f)

def get_embedding(face):
    face = face.astype("float32")
    face = np.expand_dims(face, axis=0)
    emb = model.predict(face, verbose=0)[0]
    return l2_normalizer.transform([emb])[0]

cap = cv2.VideoCapture(0)

THRESHOLD = 0.9  # seuil de reconnaissance

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    for face in faces:
        x, y, w, h = face["box"]
        x, y = abs(x), abs(y)

        face_img = rgb[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (160, 160))

        emb = get_embedding(face_img)

        distances = [euclidean(emb, known) for known in X_known]
        min_dist = min(distances)
        label = "Inconnu"

        if min_dist < THRESHOLD:
            label = y_known[np.argmin(distances)]

        # Dessin
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{label} ({min_dist:.2f})",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Reconnaissance Faciale", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
