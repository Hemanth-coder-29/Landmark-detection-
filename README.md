# Landmark Detection using Deep Learning

This is a complete end-to-end deep learning project for Landmark Detection, heavily inspired by the methodologies behind the Google Landmark Dataset v2. Our pipeline spans from raw data preprocessing to a fully functional interactive web UI.

## Project Overview

Landmark recognition is formulated as an image classification task. Given an input picture of a building or monument, the model processes the visual features and predicts the exact landmark ID, along with its confidence. This project utilizes Transfer Learning via a lightweight Convolutional Neural Network (CNN) backbone (`MobileNetV2`) to achieve strong accuracy and computational efficiency suitable for local runtimes.

If you don't have a massive multi-gigabyte dataset, this repository provides a dedicated script to **generate a mock/dummy visual dataset** locally so you can seamlessly test the engineering robustness of the training and evaluation pipelines.

## Folder Structure

```text
landmark-detection-project/
├── app/                       # Streamlit application UI
│   └── streamlit_app.py
├── config/                    # Configuration files
│   └── default.yaml
├── data/                      
│   ├── raw/                   # Raw images and train.csv
│   └── processed/             # Cleaned metadata and mapping
├── notebooks/                 # Exploratory Data Analysis
│   └── eda.ipynb
├── outputs/                   # Saved training artifacts
│   ├── models/                # Best model checkpoints (.pth)
│   ├── plots/                 # Training curves, confusion matrix
│   ├── predictions/
│   └── logs/
├── src/
│   ├── data/                  # Data loading & preprocessing
│   │   ├── generate_mock_data.py
│   │   ├── preprocess.py      # Verifies images exist & encodes labels
│   │   └── dataset.py         # PyTorch Dataset & augmentations
│   ├── models/
│   │   ├── model.py           # Backbone definition (MobileNetV2)
│   │   ├── train.py           # Training loop & Early Stopping
│   │   ├── evaluate.py        # Metrics & Confusion Matrix
│   │   └── infer.py           # Single image inference script
├── requirements.txt
├── main.py                    # Reserved for aggregate pipeline (optional)
└── README.md
```

## Setup Instructions

### 1. Install Dependencies
Make sure you have Python 3.8+ installed. Install the requirements:
```bash
pip install -r requirements.txt
```

### 2. Prepare the Data
**Option A: Dummy Dataset Generation (Recommended for initial tests)**
Generate synthetic "dummy" images with complex patterns and corresponding metadata (simulating dataset imbalances and corrupted missing images):
```bash
python src/data/generate_mock_data.py
```

**Option B: Real Google Landmark Dataset**
Place your images in `data/raw/images/` and place the metadata CSV into `data/raw/train.csv`. Ensure the structure maps properly in `config/default.yaml`.

### 3. Preprocess Dataset
The preprocessing script handles CSV loading, missing image filtering, robust path generation from ID strings, label encoding for CrossEntropyLoss, and splits the data dynamically:
```bash
python src/data/preprocess.py
```

## Running the Pipeline

### 4. Train the Model
This will initialize MobileNetV2, load the PyTorch datasets (applying normalization & data augmentations), and run epochs with tracking. The best model will be saved based on validation loss. Loss and accuracy curves are saved into `outputs/plots/`.
```bash
python src/models/train.py
```

### 5. Evaluate the Model
Evaluate the `best_model.pth` on the strictly separated validation split. This generates a classification report, top-3 accuracy matching, and a Confusion Matrix heatmap.
```bash
python src/models/evaluate.py
```

### 6. Single Image Inference
You can manually query a local image using the CLI script:
```bash
python src/models/infer.py data/raw/images/<your_image_path>.jpg
```

### 7. Interactive Demo UI (Streamlit)
To visualize how a user would interact with the model via a modern frontend, start the Streamlit Server:
```bash
streamlit run app/streamlit_app.py
```

## Results & Insights
During development, the reference project originally explored:
* Handling **hundreds of GBs of tar archives** from Google Landmark Dataset v2.
* Label Imbalance analysis.
* VGG-style implementations.

In our repository, we massively improved the code structure by migrating to a modular PyTorch structure, adding robust directory configurations in YAML, gracefully filtering missing training instances, and switching to a fast implementation backboned by `MobileNetV2`.

## Limitations & Future Improvements
* **Class Imbalance:** Currently, the mock script avoids heavy imbalances. Real Google Landmark data is characterized by long-tail distributions, requiring Focal Loss or weighted oversampling in PyTorch dataloaders.
* **Large Scale Scaling:** For 100k+ classes (like GLDv2), standard Cross Entropy fails to fit in GPU linearly; integrating Generalized Mean Pooling (GeM) or ArcFace loss are necessary next steps for metric learning.
