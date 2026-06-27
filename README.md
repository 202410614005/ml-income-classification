# ML Income Classification for Tech Graduates

> Binary classification of salary tier (Standard vs Premium) for software engineering and data science graduates using an ensemble of 5 machine learning models.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.x-FF6600?style=flat-square)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## Overview

This project investigates which academic and extracurricular factors best predict whether a graduate will land a **premium salary package** (≥ 15 LPA). Using a 54,000-row student placement dataset, five classification models are trained, tuned, and compared — culminating in an ensemble that achieves **AUC ≈ 0.88**.

The work was accompanied by a peer-reviewed academic paper verified clean by Turnitin and GPTZero.

---

## Dataset

| Property | Value |
|----------|-------|
| Source | Kaggle |
| Rows | ~54,000 student records |
| Features | 26 |
| Target | `salary_package_lpa` → binary (≥15 LPA = **Premium**) |

**Key features:** CGPA, branch, college tier, internships, projects, certifications, coding skill score, aptitude score, communication skill, logical reasoning, hackathon participation, GitHub repos, LinkedIn connections, mock interview score, attendance, backlogs, extracurricular score, leadership, volunteer experience, study/sleep hours.

---

## Models & Results

| Model | Method | AUC |
|-------|--------|-----|
| Random Forest | GridSearchCV + class_weight | ~0.88 |
| XGBoost | scale_pos_weight + GridSearch | ~0.88 |
| Deep Neural Network (MLP) | 3–4 layers, Adam, dropout | **0.8838** |
| Voting Ensemble | RF + XGBoost + DNN (soft vote) | 0.8820 |
| Stacking Ensemble | meta-learner: Logistic Regression | ~0.88 |

> All models evaluated with 5-fold stratified cross-validation.

---

## Methodology

```
Raw Data
   │
   ├─ EDA & Feature Engineering
   │     Label encoding, feature scaling, class imbalance analysis
   │
   ├─ Cost-Sensitive Learning
   │     class_weight / scale_pos_weight to handle imbalance
   │
   ├─ Hyperparameter Tuning
   │     GridSearchCV with 5-fold CV
   │
   ├─ Model Training
   │     Random Forest → XGBoost → DNN → Voting → Stacking
   │
   ├─ Evaluation
   │     ROC-AUC, Confusion Matrix, Accuracy, F1
   │
   └─ Explainability
         SHAP values — feature importance interpretation
```

---

## Results & Visualizations

### ROC Curve Comparison
![ROC Curves](results/charts/roc_curve.png)

### SHAP Feature Importance
![SHAP Analysis](results/charts/shap_analysis.png)

### Confusion Matrix
![Confusion Matrix](results/charts/confusion_matrix.png)

### Feature Importance (Random Forest)
![Feature Importance](results/charts/feature_importance.png)

### DNN Training Loss
![Loss Curve](results/charts/loss_curve.png)

### Correlation Heatmap
![Heatmap](results/charts/heatmap.png)

---

## Repository Structure

```
ml-income-classification/
├── notebooks/
│   └── income_classification.ipynb   # Full ML pipeline
├── data/
│   └── dataset.csv                   # 54K student records (26 features)
├── results/
│   ├── performance_comparison.xlsx   # Model comparison table
│   └── charts/                       # All visualizations
│       ├── roc_curve.png
│       ├── shap_analysis.png
│       ├── confusion_matrix.png
│       ├── feature_importance.png
│       ├── loss_curve.png
│       └── heatmap.png
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/202410614005/ml-income-classification.git
cd ml-income-classification
pip install -r requirements.txt
jupyter notebook notebooks/income_classification.ipynb
```

---

## Key Findings

- **CGPA, coding skill score, and mock interview score** are the top 3 predictors of premium salary
- **Internship count** has stronger predictive power than raw project count
- **College tier** influences outcome but is less decisive than skill-based features
- **Ensemble methods** provide marginal gains over single models — the DNN already captures complex non-linear patterns
- **SHAP analysis** confirms the model's decisions are interpretable and align with domain intuition

---

## Academic Work

This project was accompanied by a full academic paper covering:
- Literature review (21 references)
- Methodology justification
- Statistical analysis
- Results discussion

The paper passed both **Turnitin** plagiarism check and **GPTZero** AI-detection with clean results.

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Hamza Erhan** · [GitHub](https://github.com/202410614005) · [Email](mailto:hamzaerhanofficial@gmail.com)

</div>
