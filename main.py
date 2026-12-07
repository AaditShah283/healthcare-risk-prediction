"""Evaluate a patient-risk classifier on synthetic records."""
import sqlite3

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_data():
    rng = np.random.default_rng(42)
    n = 3000
    age = rng.integers(18, 90, n)
    bmi = rng.normal(28, 5, n)
    systolic = rng.normal(125, 16, n)
    glucose = rng.normal(105, 22, n)
    score = (-1.5 + 0.03 * (age - 45) + 0.09 * (bmi - 25)
             + 0.035 * (systolic - 120) + 0.025 * (glucose - 100))
    probability = 1 / (1 + np.exp(-score))
    records = pd.DataFrame(dict(age=age, bmi=bmi, systolic=systolic,
                                glucose=glucose, elevated_risk=rng.binomial(1, probability)))
    with sqlite3.connect(":memory:") as db:
        records.to_sql("patients", db, index=False)
        return pd.read_sql_query(
            "SELECT age, bmi, systolic, glucose, elevated_risk FROM patients "
            "WHERE age BETWEEN 18 AND 89 AND bmi > 0 AND systolic > 0 AND glucose > 0", db)


def main():
    data = load_data()
    target = data.pop("elevated_risk")
    x_train, x_test, y_train, y_test = train_test_split(
        data, target, test_size=0.25, random_state=42, stratify=target)
    models = {"Majority baseline": DummyClassifier(strategy="most_frequent"),
              "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression())}
    for name, model in models.items():
        predicted = model.fit(x_train, y_train).predict(x_test)
        print(f"{name}: accuracy={accuracy_score(y_test, predicted):.3f}, "
              f"precision={precision_score(y_test, predicted, zero_division=0):.3f}, "
              f"recall={recall_score(y_test, predicted, zero_division=0):.3f}")
        print(confusion_matrix(y_test, predicted, labels=[0, 1]))


if __name__ == "__main__":
    main()
