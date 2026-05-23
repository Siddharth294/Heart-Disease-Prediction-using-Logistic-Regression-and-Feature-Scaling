# Heart Disease Prediction using Logistic Regression and Feature Scaling

## 📌Project Overview

This project implements a machine learning solution to predict the presence of heart disease in patients using **Logistic Regression** combined with **Feature Scaling** techniques. The model is trained on a comprehensive dataset containing various medical attributes and can classify whether a patient is likely to have heart disease with high accuracy.

The project demonstrates:

 - Binary Classification
 - Logistic Regression
 - Feature Scaling using StandardScaler
 - Model Evaluation using multiple metrics
---

## 📊Problem Statement

Cardiovascular disease is one of the leading causes of death worldwide. Early detection and prediction of heart disease can significantly improve patient outcomes and enable preventive healthcare measures. 

This project addresses the following challenges:
- **Early Detection**: Develop a machine learning model that can predict heart disease risk based on patient medical attributes
- **Data Quality**: Handle and preprocess raw medical data with varying scales and distributions
- **Model Accuracy**: Build a reliable classifier that can assist healthcare professionals in diagnosis
- **Interpretability**: Create a transparent model that can explain predictions based on input features

---

## 🛠️Technologies Used

### Programming Language
- Python
### Libraries & Frameworks
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing and array operations
- **Scikit-learn** - Machine learning algorithms and preprocessing tools
  - LogisticRegression for classification
  - StandardScaler & MinMaxScaler for feature scaling
  - train_test_split for data partitioning
  - Metrics (accuracy, precision, recall, F1-score, confusion matrix)
- **Matplotlib & Seaborn** - Data visualization and exploratory data analysis
- **Jupyter Notebook** - Interactive development environment

---

## 📈Dataset

### Data Source
The project utilizes a heart disease dataset containing medical and demographic information about patients.

### Dataset Characteristics
- **Total Samples**: Variable number of patient records
- **Features**: Multiple medical attributes including:
  - **Age**: Patient age in years
  - **Sex**: Gender (0=Female, 1=Male)
  - **Chest Pain Type**: Types of chest pain experienced
  - **Resting Blood Pressure**: Systolic blood pressure at rest (mmHg)
  - **Serum Cholesterol**: Cholesterol level (mg/dl)
  - **Maximum Heart Rate**: Maximum heart rate achieved during exercise
  - **Exercise Induced Angina**: Whether exercise induces angina
  - **Thalassemia**: Blood disorder type

- **Target Variable**: Presence of heart disease (0=No disease, 1=Disease present)

### Data Preprocessing
- Handling missing values

---

## ⚙️Project Workflows

### 1. Importing Libraries

```python
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
```

---

### 2. Loading Dataset

```python
heart_df = pd.read_csv("heart.csv")
```

---

### 3. Feature and Target Selection

```python
X = heart_df.drop("target", axis=1)
y = heart_df["target"]
```

---

### 4. Train-Test Split

```python
train_test_split(X, y, test_size=0.2, random_state=42)
```

- 80% Training Data
- 20% Testing Data

---

### 5. Logistic Regression Model

```python
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
```

---

### 6. Model Prediction

```python
y_pred = model.predict(X_test)
```

---

### 7. Evaluation Metrics

The model is evaluated using:

- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix

Example:

```python
accuracy_score(y_test, y_pred)
precision_score(y_test, y_pred)
```

---

## 📈 Feature Scaling

This project also uses StandardScaler for feature scaling.

```python
from sklearn.preprocessing import StandardScaler
```

Scaling helps:

- Improve model performance
- Normalize feature values
- Speed up optimization

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

---

## 📌 Key Learning Outcomes

- Understanding Logistic Regression
- Binary Classification
- Data Preprocessing
- Feature Scaling
- Model Evaluation Metrics
- Confusion Matrix Analysis

---

## 🚀 Future Improvements

- Hyperparameter Tuning
- Cross Validation
- Feature Engineering
- Advanced Classification Models
- Deployment using Flask or Streamlit

---

## 👨‍💻 Author
Siddharth
