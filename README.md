# 🌦️ Weather Classification – Weather Image Classification

## 1. Teamwork & My Responsibilities

- **Team size:** 4 members.
- **My responsibilities:** Task distribution, demo UI design, ROI-based image analysis, and SHAP-based model explainability.

## 2. Introduction

Weather Classification is a project that applies Machine Learning and Deep Learning techniques to classify weather images into five categories:

- ☁️ **Cloudy**
- 🌫️ **Foggy**
- 🌧️ **Rainy**
- ☀️ **Shine**
- 🌅 **Sunrise**

The project uses a dataset of **1,500 images** to build and evaluate classification models, then deploy a weather recognition demo application.

## 3. Dataset

The dataset is divided into three subsets using a **7:1.5:1.5 ratio**:

| Dataset | Ratio | Number of Images |
|---|---:|---:|
| Train | 70% | 1,050 |
| Test | 15% | 225 |
| Validation | 15% | 225 |
| **Total** | **100%** | **1,500** |

**Note:** Due to repository storage limitations, the Train folder on GitHub contains only a subset of the original images (up to 100 images). The complete dataset is stored locally.

## 4. Models Used

- **CNN (Convolutional Neural Network):** Extracts image features and performs classification.
- **MobileNetV2:** An optimized CNN architecture for image classification.
- **SVM (Support Vector Machine):** A Machine Learning algorithm used for classification.

After evaluating and comparing the results, **SVM is selected for the demo application**.

## 5. Implementation Workflow

1. Inspect and evaluate the image dataset.
2. Preprocess and split the data into Train, Test, and Validation sets.
3. Train and evaluate CNN, MobileNetV2, and SVM models.
4. Compare model performance and select SVM.
5. Develop a demo application using Python and HTML.

## 6. Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Matplotlib
- HTML
- SHAP

## 7. Project Structure

```text
Weather_Classification/
│
├── src/
│   ├── app/
│   │   ├── app.py
│   │   ├── index.html
│   │   └── requirements.txt
│   │
│   ├── data_assessment/
│   │   ├── Split_Data.py
│   │   ├── danhgia_data.py
│   │   └── review_data.py
│   │
│   └── train_model/
│       ├── mobilenetV2.py
│       ├── module_cnn.py
│       └── svm.py
│
├── data_after_split/
│   ├── train/
│   ├── test/
│   └── valid/
│
└── README.md
```

## 8. Model Evaluation

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 9. Demo Application

The demo application combines Python and HTML, allowing users to upload an image and receive a prediction for one of the five weather categories using the SVM model.

## 10. Additional Features

- **Region of Interest (ROI):** Focuses on meaningful image regions for targeted analysis.
- **SHAP:** Explains model predictions by showing the contribution of input features.

---

**Weather Classification Project**

*Applying Machine Learning and Deep Learning to weather image classification.*
