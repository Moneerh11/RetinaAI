# RetinaAI

AI-Based Diabetic Retinopathy Screening System

**ARTI303 – Programming for AI | Final Project**

## 1. Project Overview

RetinaAI is an AI-based screening system designed to classify diabetic retinopathy severity using retinal fundus images.

The system uses an EfficientNetB0 deep learning model to classify images into five disease severity grades. It also uses Grad-CAM to visualize the regions that influence the model's predictions.

The project includes data cleaning, exploratory data analysis, image preprocessing, model training, evaluation, and an interactive web application.

## 2. Live Demo

The RetinaAI application is deployed using Streamlit Community Cloud.

**[Launch RetinaAI](https://retinaai-dr.streamlit.app/)**

## 3. Dataset

The project uses the FDR26 retinal fundus image dataset.

- Original dataset: 3,000 images
- Cleaned dataset: 2,999 images
- Removed images: 1 missing image
- Number of classes: 5

Dataset source: [FDR26 – Zenodo](https://zenodo.org/records/23101200)

### Disease Severity Classes

| Grade | Description |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild Diabetic Retinopathy |
| 2 | Moderate Diabetic Retinopathy |
| 3 | Severe Diabetic Retinopathy |
| 4 | Proliferative Diabetic Retinopathy |

## 4. Project Methodology

### Data Loading and Cleaning

- Load and validate dataset metadata.
- Verify image availability.
- Remove invalid records.
- Export cleaned metadata.
- Perform unit testing.

### Exploratory Data Analysis

- Analyze disease severity distribution.
- Explore demographic and clinical information.
- Visualize dataset characteristics.

### Image Preprocessing

- Ben Graham preprocessing.
- Image blending.
- Image resizing to 512 × 512 pixels.
- Dataset splitting.
- Training data augmentation and class balancing.

### Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Original cleaned dataset | 2,999 |
| Augmented images | 2,869 |
| Final training set | 5,010 |
| Validation set | 429 |
| Testing set | 429 |
| Total after augmentation | 5,868 |

Data augmentation was applied only to the training set.

### Model Training

The project uses EfficientNetB0 for five-class diabetic retinopathy classification.

The trained model is saved as:

`models/efficientnetb0_dr.keras`

### Model Evaluation

The model was evaluated using classification metrics, confusion matrices, and misclassified sample analysis.

Grad-CAM was used to provide visual explanations of model predictions.

## 5. Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 53.15% |
| Macro Precision | 53.11% |
| Macro Recall | 53.82% |
| Macro F1-Score | 52.39% |
| Weighted F1-Score | 52.31% |
| Test Samples | 429 |

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Normalized Confusion Matrix

![Normalized Confusion Matrix](results/confusion_matrix_normalized.png)

## 6. Web Application Features

The Streamlit application includes five main pages:

- **Home:** Project introduction and overview.
- **Explore:** Dataset exploration and visualization.
- **Preprocessing:** Image enhancement examples, dataset splitting, and class balancing.
- **Screening:** Image upload, severity prediction, and confidence score.
- **Evaluation:** Model performance, confusion matrices, Grad-CAM, and error analysis.

## 7. Technologies Used

- Python
- Pandas
- NumPy
- OpenCV
- Pillow
- TensorFlow and Keras
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Pytest
- Git and GitHub

## 8. Project Structure

    RetinaAI/
    ├── app.py
    ├── predict.py
    ├── pages/
    ├── src/
    ├── data/
    │   ├── cleaned_metadata.csv
    │   ├── balanced_metadata.csv
    │   └── demo_images/
    ├── models/
    │   └── efficientnetb0_dr.keras
    ├── results/
    │   ├── evaluation_summary.json
    │   ├── confusion_matrix.png
    │   ├── confusion_matrix_normalized.png
    │   └── misclassified_samples.csv
    ├── tests/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## 9. Installation and Usage

Clone the repository:

    git clone https://github.com/Moneerh11/RetinaAI.git

Navigate to the project directory:

    cd RetinaAI

Install the required libraries:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app.py

Run unit tests:

    python -m pytest

The full image dataset is not included in the repository. It can be downloaded from the original dataset source when needed for preprocessing and training.

## 10. Team Members and Contributions

| Team Member | Contribution |
|---|---|
| Moneerh | Data loading, validation, cleaning, unit testing, GitHub management, and deployment |
| Refah | Exploratory data analysis and visualization |
| Heba | Image preprocessing, dataset splitting, and data augmentation |
| Zainab | Model development, training, and prediction |
| Ghadah | Model evaluation, Grad-CAM, and error analysis |

## 11. Limitations

- The model has limited classification accuracy.
- Similar disease severity grades can be difficult to distinguish.
- Image quality may affect prediction performance.
- Grad-CAM highlights influential image regions but does not confirm clinical abnormalities.
- Further training and clinical validation are required before real-world medical use.

## 12. Medical Disclaimer

RetinaAI is an academic project developed for educational and research purposes.

It is not a medical diagnostic tool and should not replace professional evaluation by a qualified ophthalmologist.
