import os
import pickle
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from utils import preprocess_image

DATASET_PATH = "dataset"
MODEL_PATH = "models/knn_model.pkl"

def train_model():
    X = [] # Caractéristiques
    y = [] # Labels (noms)
    labels_names = []

    print("--- Début de l'entraînement ---")
    
    for name in os.listdir(DATASET_PATH):
        person_dir = os.path.join(DATASET_PATH, name)
        if not os.path.isdir(person_dir):
            continue
            
        labels_names.append(name)
        label_id = len(labels_names) - 1
        
        for img_file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_file)
            features = preprocess_image(img_path)
            
            if features is not None:
                X.append(features)
                y.append(label_id)
                print(f"Image chargée pour : {name}")

    # Création et entraînement du KNN
    # n_neighbors=3 : regarde les 3 visages les plus proches
    knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knn.fit(X, y)

    # Sauvegarde du modèle et de la liste des noms
    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump((knn, labels_names), f)
    
    print(f"--- Succès ! Modèle sauvegardé dans {MODEL_PATH} ---")

if __name__ == "__main__":
    train_model()