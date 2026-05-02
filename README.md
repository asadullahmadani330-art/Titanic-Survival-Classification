# 🚢 Titanic Survival Classification

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

This project builds a machine learning model to predict passenger survival on the Titanic disaster dataset. The workflow includes data preprocessing, feature selection, model training using Logistic Regression, and evaluation using standard classification metrics.

## 📊 Dataset

- **Source:** [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic)
- **Records:** 891 passengers
- **Features:** Pclass, Sex, Age, Fare, Embarked, and more

## 🔧 Project Pipeline

1. **Data Loading** — Load the Titanic training dataset
2. **Data Preprocessing** — Handle missing values (Age, Embarked, Cabin), encode categorical features
3. **Feature Selection** — Select key features: Pclass, Sex, Age, Fare
4. **Train-Test Split** — 80/20 split with random state for reproducibility
5. **Model Training** — Logistic Regression (max_iter=1000)
6. **Evaluation** — Accuracy, Confusion Matrix, Classification Report
7. **Prediction** — Generate predictions for all passengers

## 📈 Results

### Model Performance
- **Accuracy:** 80.45%

### Survival Distribution & Gender Analysis
![Survival Distribution](images/survival_distribution.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

| Metric    | Precision | Recall | F1-Score |
|-----------|-----------|--------|----------|
| Not Survived | 0.82  | 0.86   | 0.84     |
| Survived     | 0.78  | 0.73   | 0.76     |

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the model
python titanic_model.py
```

## 📁 Project Structure

```
├── titanic_model.py      # Main model script
├── train.csv             # Training dataset
├── predictions.csv       # Model predictions output
├── requirements.txt      # Python dependencies
├── images/               # Visualization outputs
│   ├── survival_distribution.png
│   └── confusion_matrix.png
└── README.md
```

## 🛠️ Technologies Used

- **Python** — Core programming language
- **Pandas** — Data manipulation
- **NumPy** — Numerical computing
- **scikit-learn** — Machine learning (Logistic Regression)
- **Matplotlib & Seaborn** — Data visualization
