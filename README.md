# RetinaAI
## AI-Based Diabetic Retinopathy Screening System

**ARTI303 – Programming for AI | Final Project**

---

## 1. Project Overview

RetinaAI is an AI-based screening system designed to classify diabetic retinopathy severity using retinal fundus images.

The system uses an EfficientNetB0 deep learning model to classify images into five diabetic retinopathy severity grades. It also uses Grad-CAM to visualize the regions that influence the model's predictions.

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

- Apply Ben Graham preprocessing.
- Blend original and enhanced images.
- Resize images to 512 × 512 pixels while preserving the aspect ratio.
- Split the dataset into training, validation, and testing sets.
- Apply data augmentation to the training set.
- Balance the training classes.

### Dataset Distribution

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

### Model Training

The project uses EfficientNetB0 for five-class diabetic retinopathy classification.

The processed images were resized to 224 × 224 pixels for model training and prediction to match the EfficientNetB0 input requirements.

The model was trained for a maximum of 20 epochs. Early Stopping stopped training after 16 epochs, and the best checkpoint was restored from epoch 11 based on validation loss.

The trained model is saved as:

`models/efficientnetb0_dr.keras`

### Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Normalized confusion matrix
- Misclassified sample analysis

Grad-CAM was also used to provide visual explanations of model predictions.

## 5. Model Performance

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

These results indicate that further improvements are needed to increase classification performance and reliability.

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
- **Evaluation:** Model performance, confusion matrices, Grad-CAM visualizations, and error analysis.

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

```text
RetinaAI/
├── app.py
├── predict.py
├── train.py
├── pages/
│   ├── 1_Explore.py
│   ├── 2_Preprocessing.py
│   ├── 3_...
│   ├── 4_Screening.py
│   └── 5_Evaluation.py
├── src/
│   ├── model.py
│   └── evaluation.py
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
```

## 9. Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Moneerh11/RetinaAI.git 
```

### 2. Navigate to the Project Directory

```bash
cd RetinaAI
```

### 3. Install the Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

### 5. Run Unit Tests

To run the prediction tests:

```bash
python tests/test_prediction.py
```

To run the EDA tests:

```bash
python -m pytest tests/test_eda.py -v
```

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
- Further training, performance improvements, and clinical validation are required before real-world medical use.

## 12. Medical Disclaimer

RetinaAI is an academic project developed for educational and research purposes.

It is not a medical diagnostic tool and should not replace professional evaluation by a qualified ophthalmologist.