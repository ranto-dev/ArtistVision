import cv2
import pickle
import numpy as np

MODEL_PATH = "models/knn_model.pkl"

# Charger le modèle entraîné
try:
    with open(MODEL_PATH, 'rb') as f:
        model, class_names = pickle.load(f)
except FileNotFoundError:
    print("Erreur : Entraînez d'abord le modèle avec train.py")
    exit()

# Détecteur de visages pré-entraîné d'OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Extraire la zone du visage
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (100, 100)).flatten().reshape(1, -1)

        # Prédiction KNN
        prediction = model.predict(roi_gray)
        probability = model.predict_proba(roi_gray) # Optionnel: pour la confiance
        
        name = class_names[prediction[0]]
        conf = np.max(probability)

        # Affichage (On n'affiche le nom que si la confiance est correcte)
        color = (0, 255, 0) if conf > 0.6 else (0, 0, 255)
        label = f"{name} ({conf*100:.1f}%)"
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow('Reconnaissance Faciale KNN', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()