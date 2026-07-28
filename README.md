# Human Cognitive Performance & Burnout Detection System

An end-to-end machine learning pipeline and interactive web interface designed to evaluate cognitive performance metrics, identify natural behavioral personas, and flag acute burnout risks based on daily lifestyle habits and demographic data.

---

## 📌 Executive Summary

Modern high-stress work environments require non-invasive methods to assess mental fatigue and performance. Using a dataset of **80,000 individuals**, this project models the complex, non-linear relationships between routine behavioral inputs (sleep, stress, screen time, caffeine intake, exercise) and cognitive test outputs.

The repository includes data validation, exploratory data analysis, **K-Means clustering** for persona identification, dual **Random Forest** supervised models (multi-output regression and classification), and an interactive **Gradio web application** for real-time diagnostic reporting.

---

## 🎯 Key Objectives

* **Predict Continuous Cognitive Scores:** Multi-output regression to forecast `Cognitive_Score`, `Reaction_Time`, and `Memory_Test_Score`.
* **Classify High Performers & Burnout Risk:** Detect top-tier cognitive performers (top 25%) and flag early signs of acute burnout.
* **Standardized Preprocessing Pipeline:** Robust scaling, categorical encoding, and feature transformation without data leakage.
* **Interactive Deployment:** A lightweight Gradio clinical/diagnostic interface providing real-time biomarker insights and lifestyle recommendations.

---

## 📊 Model Performance Highlights

| Model Task | Target Variable | Architecture | Primary Metric | Score |
| --- | --- | --- | --- | --- |
| **Regression** | `Cognitive_Score` | Random Forest Regressor | **R² Score** | **0.98** |
| **Regression** | `Cognitive_Score` | Random Forest Regressor | **RMSE** | **3.41** |
| **Classification** | `High_Performer` (Top 25%) | Random Forest Classifier | **Accuracy** | **96%** |
| **Classification** | `High_Performer` (Top 25%) | Random Forest Classifier | **F1-Score** | **0.93** |

---

## ⚙️ Methodology & Pipeline Overview

```
[ Raw Data (80k Records) ]
           │
           ▼
[ Data Quality Audit & Cleaning ] ── (0% Missing Values Confirmed)
           │
           ▼
[ Unsupervised Clustering (K-Means) ] ── (k = 3 Behavioral Personas)
           │
           ▼
[ Preprocessing & Feature Encoding ] ── (One-Hot Encoding, Drop Uninformative IDs)
           │
           ├────────────────────────────────────────┐
           ▼                                        ▼
[ Task A: Random Forest Regressor ]      [ Task B: Random Forest Classifier ]
(Predicts Continuous Cognitive Score)    (Flags High Performers & Burnout Risk)
           │                                        │
           └───────────────────┬────────────────────┘
                               ▼
            [ Interactive Gradio Web Interface ]

```

### 1. Data Cleaning & Exploratory Analysis

* **Dataset Size:** 80,000 rows × 13 features (`human_cognitive_performance.csv`).
* **Audit:** 0% missing values across all columns.
* **Feature Filtering:** The prior prediction feature `AI_Predicted_Score` was explicitly excluded to prevent target leakage.

### 2. Unsupervised Clustering (K-Means)

* Numerical and encoded features were scaled using `StandardScaler`.
* Using the **Elbow Method** on a 20,000-row sample, an optimal point was identified at **$k = 3$ clusters**, establishing three distinct behavioral personas across the population.

### 3. Supervised Machine Learning

* **Dataset Split:** 80% Training (64,000) / 20% Testing (16,000) with fixed random seeding.
* **Regression Model:** 50 decision trees, maximum depth of 12. Captures complex feature interactions across lifestyle parameters.
* **Classification Model:** 50 decision trees, maximum depth of 12. Evaluates binary target (`High_Performer` $> 75.83$ threshold score).

---

## 🛠️ Project Structure

```text
cognitive-performance-ai/
├── assets/                          # Generated plots and confusion matrices
│   ├── confusion_matrix_full.png
│   ├── confusion_matrix_lifestyle.png
│   ├── correlation_heatmap.png
│   ├── feature_importance_reg_full.png
│   └── feature_importance_reg_lifestyle.png
├── data/
│   └── human_cognitive_performance.csv   # Raw dataset
├── models/                          # Serialized model artifacts (.pkl, .json)
│   ├── clf_full.pkl
│   ├── reg_full.pkl
│   ├── clf_lifestyle.pkl
│   ├── reg_lifestyle.pkl
│   └── metrics.json
├── notebooks/
│   └── original_colab_notebook.ipynb  # Initial EDA and experimental notebook
├── src/
│   └── train.py                     # Main training pipeline script
├── .gitignore
└── README.md

```

---

## 🚀 Interactive Gradio Application

The repository includes a web dashboard built with Gradio that accepts non-technical inputs and outputs an instant personalized report:

* **User Inputs:** Age, Gender, Sleep Duration, Stress Level, Daily Screen Time, Caffeine Intake, Diet Type, Exercise Frequency.
* **Outputs:** Predicted Cognitive Score (0–100), Performance Tier, Burnout Risk Flag, and automated lifestyle advice based on clinical heuristics.

---

## 💡 Discussion & Key Insights

1. **Feature Drivers:** Initial model evaluation demonstrated near-perfect metrics ($R^2 = 0.98$). Analysis shows this is heavily influenced by direct cognitive sub-tests (`Reaction_Time` and `Memory_Test_Score`).
2. **Lifestyle vs. Full Models:** To isolate pure behavioral influence, secondary models (`reg_lifestyle.pkl` / `clf_lifestyle.pkl`) were built using strictly non-cognitive lifestyle inputs, offering a realistic baseline for passive habit tracking.
3. **Dataset Characteristics:** The smooth distribution and zero missingness indicate characteristics consistent with curated benchmark datasets. Results illustrate robust pipeline methodology and model architecture.

---

## 🔬 Future Enhancements

* [ ] Integrate hyperparameter optimization using `Optuna` or `GridSearchCV`.
* [ ] Evaluate additional gradient boosted decision trees (`XGBoost`, `LightGBM`).
* [ ] Conduct cross-dataset validation against observational field studies.

---

## 📖 References

* **Dataset Source:** [Kaggle - Human Cognitive Performance Analysis](https://www.kaggle.com/datasets/samxsam/human-cognitive-performance-analysis)
