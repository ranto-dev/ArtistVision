# Facial Recognition System using KNN

## 📖 About

This project is a lightweight **Facial Recognition System** built with Python. It utilizes the **K-Nearest Neighbors (KNN)** algorithm to classify and identify faces based on a provided dataset. Unlike complex deep learning models, this approach is computationally efficient and provides a great introduction to the intersection of Computer Vision and Machine Learning.

The system works by extracting pixel-intensity features from facial images, training a KNN classifier, and performing real-time inference via a webcam feed.

## 🚀 Features

- **Automated Training**: Scans a structured directory to learn multiple faces automatically.
- **Real-time Recognition**: Identifies faces via webcam with a confidence percentage.
- **Modular Architecture**: Separated logic for image preprocessing, training, and inference.
- **Face Detection**: Uses Haar Cascades to locate faces in a frame before classification.

## 🛠️ Tech Stack

- **Language**: Python 3.x
- **Computer Vision**: [OpenCV](https://opencv.org/) (Image processing and webcam handling)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/) (KNN implementation)
- **Data Handling**: [NumPy](https://numpy.org/)
- **Serialization**: Pickle (For saving/loading the trained model)

## ⚡ Quick Start

### 1. Prerequisites

Ensure you have the required libraries installed:

```bash
pip install opencv-python scikit-learn numpy

```

### 2. Prepare your Dataset

Organize your images in the `dataset/` folder. Create a sub-folder for each person:

```text
dataset/
├── alice/
│   ├── img1.jpg
│   └── img2.jpg
└── bob/
    ├── img1.jpg
    └── img2.jpg

```

### 3. Train the Model

Run the training script to process the images and generate the `.pkl` model file:

```bash
python train.py

```

### 4. Run Recognition

Launch the real-time recognition system:

```bash
python main.py

```

_Press **'q'** to exit the webcam view._

## ✍️ Author

**Ranto Andrianandraina**

- GitHub: [ranto-dev](https://github.com/ranto-dev)
- Project: Facial Recognition KNN
