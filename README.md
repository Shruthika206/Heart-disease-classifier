# 🫀 Heart Disease Classification using Random Forest

This project predicts **heart disease presence** using the **Random Forest Classifier**.  
It focuses on **data preprocessing**, **missing value imputation**, **hyperparameter tuning**, and **model sensitivity analysis** to ensure robust performance.

---

## 📘 Overview

Heart disease remains one of the leading causes of death globally.  
This project aims to build a reliable machine learning model that can classify patients as **Healthy** or **Unhealthy** based on medical attributes.

The dataset undergoes preprocessing to handle missing values, categorical encoding, and type conversions before applying a **Random Forest Classifier** optimized using **RandomizedSearchCV**.

---

## 🧠 Key Features

- Cleans and preprocesses raw medical data  
- Handles missing and ambiguous values (`?`, `NaN`) safely  
- Encodes categorical variables using one-hot encoding  
- Tunes hyperparameters with **RandomizedSearchCV**  
- Evaluates model with **classification metrics**  
- Performs **sensitivity analysis** on `max_depth` to observe accuracy variation  

---

## ⚙️ Tech Stack

| Category | Tools/Libraries |
|-----------|----------------|
| Language | Python |
| Data Handling | pandas, numpy |
| Machine Learning | scikit-learn |
| Statistics | scipy.stats |
| Evaluation | accuracy_score, classification_report |

---

## 🧩 Data Preprocessing Steps

1. Replace ambiguous values (`?`) with `NaN`
2. Convert categorical features (`sex`, `cp`, `fbs`, etc.) to `object` type
3. Handle missing values with **SimpleImputer** (`strategy='most_frequent'`)
4. Encode categorical variables using **get_dummies()**
5. Split dataset into **train (80%)** and **test (20%)**

---

## 🔍 Model Tuning

The project uses **RandomizedSearchCV** for efficient hyperparameter tuning:

| Parameter | Distribution |
|------------|---------------|
| `n_estimators` | randint(50, 500) |
| `max_depth` | randint(1, 20) |
| `min_samples_split` | randint(2, 10) |
| `min_samples_leaf` | randint(1, 5) |

---

## 📊 Evaluation Metrics

After training the tuned Random Forest model, results are evaluated using:

- **Accuracy Score**
- **Classification Report (Precision, Recall, F1-Score)**



