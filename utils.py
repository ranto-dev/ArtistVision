import cv2
import numpy as np

def preprocess_image(image_path, size=(100, 100)):
    # Charger en niveaux de gris pour simplifier le calcul
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    # Redimensionnement uniforme
    img = cv2.resize(img, size)
    # Aplatir l'image (100x100 -> vecteur de 10 000 points)
    return img.flatten()