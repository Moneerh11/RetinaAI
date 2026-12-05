# RetinaAI
## AI-Based Diabetic Retinopathy Screening System

**ARTI303 – Programming for AI | Final Project**

---

## 1. Project Overview

RetinaAI is an AI-based screening system designed to classify diabetic retinopathy severity using retinal fundus images.

The system uses an EfficientNetB0 deep learning model to classify retinal images into five diabetic retinopathy severity grades. It also uses Grad-CAM to visualize image regions that influence the model's predictions.

The project covers the complete AI development workflow, including data loading, validation, cleaning, exploratory data analysis, image preprocessing, model training, evaluation, and deployment through an interactive web application.

## 2. Problem Definition

Diabetic retinopathy is an eye condition associated with diabetes that can lead to vision loss if not identified and managed appropriately.

Examining retinal fundus images is an important part of screening. RetinaAI explores how deep learning can be used to automatically classify retinal images according to diabetic retinopathy severity.

### Target Users

- Researchers working on medical image analysis.
- Students studying artificial intelligence and healthcare applications.
- Healthcare professionals interested in AI-assisted retinal image screening.

### Project Objectives

- Develop an AI model to classify diabetic retinopathy into five severity grades.
- Prepare and process retinal fundus images for deep learning.
- Evaluate model performance using standard classification metrics.
- Provide an interactive application for image screening.
- Visualize model performance and prediction explanations.

### System Input and Output

| Component | Description |
|---|---|
| Input | Retinal fundus image |
| AI Model | EfficientNetB0 |
| Output | Predicted diabetic retinopathy grade |
| Additional Output | Prediction confidence score |
| Explainability | Grad-CAM visualization |

### Why Artificial Intelligence?

Deep learning can learn visual patterns from retinal fundus images and use these patterns to classify disease severity. This project investigates the potential of AI-assisted image classification as an academic screening approach.

## 3. Live Demo

The RetinaAI application is deployed using Streamlit Community Cloud.

**[Launch RetinaAI](https://retinaai-dr.streamlit.app/)**

## 4. Dataset

The project uses the FDR26 retinal fundus image dataset.

- Original dataset: 3,000 images.
- Cleaned dataset: 2,999 images.
- Removed images: 1 missing image.
- Number of classes: 5.

**Dataset source:** [FDR26 – Zenodo](https://zenodo.org/records/23101200)

### Dataset License and Usage

The original Zenodo record lists CC BY 4.0 and MIT License information.

Users should refer to the original dataset record and its associated license details when reusing or redistributing the dataset.

### Disease Severity Classes

| Grade | Description |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild Diabetic Retinopathy |
| 2 | Moderate Diabetic Retinopathy |
| 3 | Severe Diabetic Retinopathy |
| 4 | Proliferative Diabetic Retinopathy |

## 5. Project Methodology

### 5.1 Data Loading and Cleaning

The data loading and cleaning stage includes:

- Loading dataset metadata.
- Validating metadata and image availability.
- Checking image readability.
- Identifying missing values and duplicate records.
- Removing invalid records.
- Exporting cleaned metadata.
- Performing unit testing.

### 5.2 Exploratory Data Analysis (EDA)

The exploratory data analysis stage includes:

- Analyzing diabetic retinopathy grade distribution.
- Exploring demographic and clinical information.
- Examining image dimensions and characteristics.
- Visualizing dataset characteristics.
- Analyzing image brightness and contrast.

### 5.3 Image Preprocessing

The preprocessing pipeline includes:

- Applying Ben Graham preprocessing.
- Blending original and enhanced images.
- Resizing images to 512 × 512 pixels while preserving the aspect ratio.
- Splitting the dataset into training, validation, and testing sets.
- Applying data augmentation to the training set.
- Balancing the training classes.

Data augmentation techniques include rotation, horizontal flipping, brightness adjustment, and contrast adjustment.

### 5.4 Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Original cleaned dataset | 2,999 |
| Original training images | 2,141 |
| Augmented training images | 2,869 |
| Final training set | 5,010 |
| Validation set | 429 |
| Testing set | 429 |
| **Total after augmentation** | **5,868** |

Data augmentation was applied only to the training set. The validation and testing sets contain original images only.

### 5.5 Model Training

The project uses EfficientNetB0 for five-class diabetic retinopathy classification.

The processed images are resized to 224 × 224 pixels for model training and prediction to match the model's input requirements.

Training configuration:

- Model architecture: EfficientNetB0.
- Number of output classes: 5.
- Maximum epochs: 20.
- Early Stopping: Enabled.
- Training stopped after 16 epochs.
- Best checkpoint: Epoch 11.
- Best weights restored based on validation loss.

The trained model is saved as:

`models/efficientnetb0_dr.keras`

### 5.6 Model Evaluation

The model was evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Normalized confusion matrix.
- Misclassified sample analysis.

Grad-CAM was also used to visualize image regions that influence model predictions.

## 6. Model Performance

The trained EfficientNetB0 model was evaluated on an independent test set containing 429 retinal fundus images across five diabetic retinopathy severity classes.

The final evaluation results are:

| Metric | Result |
|---|---:|
| Test Accuracy | 55.24% |
| Macro Precision | 55.76% |
| Macro Recall | 55.58% |
| Macro F1-Score | 55.43% |
| Weighted Precision | 55.93% |
| Weighted Recall | 55.24% |
| Weighted F1-Score | 55.36% |
| Test Samples | 429 |

The model correctly classified 237 images and misclassified 192 images.

Macro-averaged metrics provide an overview of performance across all five classes, while weighted metrics account for the number of samples in each class.

The results show that model performance varies across severity grades. The Moderate class achieved the lowest F1-score, while the Proliferative class achieved the highest F1-score.

These results indicate that further improvements are needed to increase classification performance and reliability.

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Normalized Confusion Matrix

![Normalized Confusion Matrix](results/confusion_matrix_normalized.png)

## 7. Web Application Features

The Streamlit application includes five main pages:

- **Home:** Project introduction and overview.
- **Explore:** Dataset exploration and visualization.
- **Preprocessing:** Image enhancement examples, dataset splitting, and class balancing.
- **Screening:** Image upload, severity prediction, and confidence score.
- **Evaluation:** Model performance, confusion matrices, Grad-CAM visualizations, and error analysis.

### Application Outputs

The application provides:

- Predicted diabetic retinopathy severity grade.
- Prediction confidence score.
- Model evaluation metrics.
- Confusion matrix visualizations.
- Grad-CAM visual explanations.
- Misclassified sample analysis.

## 8. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Image Processing | OpenCV, Pillow |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Testing | Pytest |
| Version Control | Git, GitHub |

## 9. Project Structure

```text
RetinaAI/
│
├── app.py
├── predict.py
├── train.py
├── ui_theme.py
├── config.json
├── requirements.txt
├── README.md
├── .gitignore
│
├── pages/
│   ├── 2_Explore.py
│   ├── 3_Preprocess.py
│   ├── 4_Screening.py
│   └── 5_Evaluation.py
│
├── src/
│   ├── __init__.py
│   ├── augment_data.py
│   ├── check_augmented_data.py
│   ├── check_processed_data.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── gradcam.py
│   ├── model.py
│   ├── prepare_demo_images.py
│   ├── preprocessing.py
│   ├── run_preprocessing.py
│   └── split_data.py
│
├── data/
│   ├── Fundus_FDR26/
│   ├── processed_images/
│   ├── balanced_augmented_images/
│   ├── demo_images/
│   ├── metadata_classification_DR.xlsx
│   ├── cleaned_metadata.csv
│   ├── processed_metadata.csv
│   ├── split_metadata.csv
│   └── balanced_metadata.csv
│
├── models/
│   └── efficientnetb0_dr.keras
│
├── results/
│   ├── confusion_matrix.png
│   ├── confusion_matrix_normalized.png
│   ├── evaluation_summary.json
│   └── misclassified_samples.csv
│
└── tests/
    ├── preprocessing_demo.py
    ├── resize_demo.py
    ├── test_data_loader.py
    ├── test_eda.py
    ├── test_evaluation.py
    ├── test_gradcam.py
    ├── test_prediction.py
    └── test_preprocessing.py
```

**Note:** The full image dataset is not included in the repository. Some data files and directories are generated during preprocessing and augmentation.

## 10. Installation and Usage

### 10.1 Clone the Repository

```bash
git clone https://github.com/Moneerh11/RetinaAI.git
```

### 10.2 Navigate to the Project Directory

```bash
cd RetinaAI
```

### 10.3 Install the Required Libraries

```bash
python -m pip install -r requirements.txt
```

### 10.4 Run the Streamlit Application

```bash
streamlit run app.py
```

### 10.5 Run Unit Tests

To run all project tests:

```bash
python -m pytest tests -v
```

The project currently includes 25 passing tests.

### Dataset Setup

The full image dataset is not included in the repository. It can be downloaded from the original dataset source:

https://zenodo.org/records/23101200

The dataset should be placed in the appropriate directories according to the paths specified in `config.json` and the preprocessing pipeline.

## 11. Team Members and Contributions

| Team Member | Contribution |
|---|---|
| Moneerh | Data loading, validation, cleaning, unit testing, GitHub management, and deployment |
| Refah | Exploratory data analysis and visualization |
| Heba | Image preprocessing, dataset splitting, and data augmentation |
| Zainab | Model development, training, and prediction |
| Ghadah | Model evaluation, Grad-CAM, and error analysis |

## 12. Limitations and Future Improvements

### Limitations

- The model has limited classification accuracy.
- Similar disease severity grades can be difficult to distinguish.
- Image quality may affect prediction performance.
- Grad-CAM highlights regions that influence model predictions but does not confirm clinical abnormalities.
- The model has not undergone clinical validation.

### Future Improvements

- Improve classification performance through further model experimentation.
- Explore alternative deep learning architectures.
- Improve the classification of visually similar severity grades.
- Evaluate the model using additional retinal fundus datasets.
- Perform further validation before considering real-world clinical applications.

## 13. Medical Disclaimer

RetinaAI is an academic project developed for educational and research purposes.

It is not a medical diagnostic tool and should not replace professional evaluation by a qualified ophthalmologist.

The model's predictions are experimental and should not be used to make medical decisions.

## 14. AI Usage Report

The AI Usage Report documents the use of AI tools
throughout the project, including prompts, generated
suggestions, human review, corrections, and validation.

See [AI Usage Report](AI_Usage_Report.pdf).