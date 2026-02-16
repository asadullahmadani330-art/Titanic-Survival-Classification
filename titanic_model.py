"""
=========================================
TITANIC SURVIVAL CLASSIFICATION PROJECT
=========================================

Goal:
Predict whether a passenger survived using machine learning.

Dataset:
Kaggle Titanic - Machine Learning from Disaster
File used: train.csv
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

# ===============================
# 2. CLEAN AND PREPROCESS DATA
# ===============================
def preprocess_data(df):
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
    df.drop("Cabin", axis=1, inplace=True)
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df.drop(["Name", "Ticket", "PassengerId"], axis=1, inplace=True)
    return df

# ===============================
# 3. SPLIT FEATURES AND TARGET
# ===============================
def split_data(df):
    X = df[["Pclass", "Sex", "Age", "Fare"]]
    y = df["Survived"]
    return train_test_split(X, y, test_size=0.2, random_state=42)

# ===============================
# 4. TRAIN MODEL
# ===============================
def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model

# ===============================
# 5. EVALUATE MODEL
# ===============================
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("\nModel Evaluation Results")
    print("=" * 30)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# ===============================
# 6. PREDICT FIRST 10 PASSENGERS
# ===============================
def predict_first_10(model, df):
    features = ["Pclass", "Sex", "Age", "Fare"]
    df_features = df[features].copy()

    predictions = model.predict(df_features)

    df_display = df[features].copy()
    df_display["Predicted_Survived_Text"] = predictions
    df_display["Predicted_Survived_Text"] = df_display["Predicted_Survived_Text"].map({0: "Did not survive", 1: "Survived"})

    print("\nSample Predictions (first 10 passengers):")
    print(df_display.head(10))

# ===============================
# 7. PREDICT ALL PASSENGERS AND SAVE TO CSV
# ===============================
def predict_all_passengers(model, df):
    features = ["Pclass", "Sex", "Age", "Fare"]
    df_features = df[features].copy()

    all_predictions = model.predict(df_features)

    df["Predicted_Survived"] = all_predictions
    df["Predicted_Survived_Text"] = df["Predicted_Survived"].map({0: "Did not survive", 1: "Survived"})

    df.to_csv(r"C:\Users\asadu\Desktop\Titanic project\predictions.csv", index=False)
    print("\nPredictions for all passengers saved to predictions.csv")

def main():
    print("Loading data...")
    df = load_data(r"C:\Users\asadu\Desktop\Titanic project\train.csv")  

    print("Preprocessing data...")
    df = preprocess_data(df)

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = split_data(df)

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    evaluate_model(model, X_test, y_test)

    print("Predicting first 10 passengers...")
    predict_first_10(model, df)

    print("Predicting all passengers and saving to CSV...")
    predict_all_passengers(model, df)


if __name__ == "__main__":
    main()
