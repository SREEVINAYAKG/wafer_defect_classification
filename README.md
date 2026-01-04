## Automated Wafer Defect Classification using CNN (WM-811K)
### Project Overview

This project implements an end-to-end deep learning pipeline to automatically detect and classify semiconductor wafer defects using Convolutional Neural Networks (CNNs) trained on the WM-811K wafer map dataset from Kaggle.
A Flask-based web application is developed to allow users to upload wafer images and receive real-time defect predictions.

The system aims to improve manufacturing yield, reduce manual inspection cost, and minimize material waste in semiconductor fabrication.

### Objectives

- Automate wafer inspection using image-based deep learning

- Identify type of defect for defective wafers (multi-class classification)

- Provide a user-friendly web interface for users to upload image and verify.

- Enable future retraining using user-labeled images

### Dataset

- Dataset Name: WM-811K (Wafer Map Dataset)
- Defect Classes:
    - Center
    - Donut
    - Edge-Loc
    - Edge-Ring
    - Loc
    - Near-Full
    - Random
    - Scratch

- Dataset is highly imbalanced, handled using sampling and augmentation
- Dataset files are not included in the repository due to size constraints.

### Project Flow
#### 1️. Data Preprocessing

- Convert wafer maps to grayscale images
- Normalize pixel values
- Resize images to fixed resolution
- Handle missing and inconsistent labels
- Balance dataset using sampling techniques

#### 2. Model Architecture

- Framework: TensorFlow + Keras

- Model Type: Convolutional Neural Network (CNN)

- Architecture includes:

    - Convolution layers for spatial feature extraction

    - MaxPooling layers for dimensionality reduction

    - Fully connected layers for classification

    - Softmax output layer for multi-class prediction

CNNs are used because they automatically learn spatial defect patterns, unlike traditional machine learning models that require manual feature extraction.

#### 3 Model Training

- Optimizer: Adam

- Loss Function: Categorical Crossentropy

- Metrics: Accuracy, Precision, Recall, F1-score

- GPU acceleration used for faster training(tried cpu taking lot of time)

- Performance evaluated using macro F1-score due to class imbalance

#### 4. Web Application (Flask)

- Upload wafer image

- Image preprocessing on backend

- Model inference using trained .h5 model

- Displays:

    - Predicted defect class

    - Confidence score

    - Top-3 predictions

Allows users to upload known-labeled images for future retraining

### Tech Stack
#### Programming Language
- Python
#### Libraries & Frameworks

- TensorFlow / Keras – Deep learning

- NumPy, Pandas – Data processing

- OpenCV – Image processing

- Scikit-learn – Metrics and evaluation

- Flask – Web backend

- HTML/CSS – Frontend UI

### Results

- Validation Accuracy: ~80%

- Strong performance on major defect classes

- Macro F1-score used for fair evaluation across all classes

- Real-time inference via web application