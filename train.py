import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # désactive GPU (évite erreurs CUDA)

import cv2
import numpy as np
import pickle
from mtcnn.mtcnn import MTCNN
from sklearn.preprocessing import Normalizer
from keras.models import load_model

# Chargement modèle FaceNet
model = load_model("facenet_keras.h5")
detector = MTCNN()
l2_normalizer = Normalizer("l2")

DATASET_PATH = "dataset"

def extract_face(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(img)

    if len(faces) == 0:
        return None

    x, y, w, h = faces[0]["box"]
    x, y = abs(x), abs(y)

    face = img[y:y+h, x:x+w]
    face = cv2.resize(face, (160, 160))
    return face

def get_embedding(face):
    face = face.astype("float32")
    face = np.expand_dims(face, axis=0)
    embedding = model.predict(face, verbose=0)[0]
    return l2_normalizer.transform([embedding])[0]

X, y = [], []

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        face = extract_face(img_path)

        if face is None:
            continue

        emb = get_embedding(face)
        X.append(emb)
        y.append(person)

with open("embeddings.pkl", "wb") as f:
    pickle.dump((X, y), f)

print("✅ Embeddings générés avec succès")
print(f"👤 Personnes enregistrées : {set(y)}")
