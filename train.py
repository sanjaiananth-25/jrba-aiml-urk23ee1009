import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from prep import load_raw, clean_customers

# Numerical input features
NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

# Categorical input features
CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# AI-assisted (ChatGPT) - Task 2
def split_data(df, features=FEATURES):
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )
# AI-assisted (ChatGPT) - Task 2
def build_pipeline(model, numeric=NUMERIC,
                   categorical=CATEGORICAL):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# AI-assisted (ChatGPT) - Task 2
def evaluate(pipe, X_test, y_test):

    pred = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(
            y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(
            y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(
            y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]).tolist()
    }
# AI-assisted (ChatGPT) - Task 2
def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    results = []

    for group, rows in data.groupby("group", sort=True):

        results.append({
            "group": group,
            "customers": len(rows),
            "actual_churn_pct": round(
                rows["actual"].mean() * 100, 1),
            "predicted_churn_pct": round(
                rows["predicted"].mean() * 100, 1),
            "recall": round(
                recall_score(
                    rows["actual"],
                    rows["predicted"],
                    zero_division=0
                ), 3)
        })

    return pd.DataFrame(results).set_index("group")
# AI-assisted (ChatGPT) - Task 2
def main():

    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    X_train, X_test, y_train, y_test = split_data(df)

    print("Training customers:", len(X_train))
    print("Testing customers:", len(X_test))
    print("Test churners:", y_test.sum())

    models = {
        "baseline": DummyClassifier(
            strategy="most_frequent"),

        "logistic": LogisticRegression(
            max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42)
    }

    metrics = {}

    # Train and evaluate four models
    for name, model in models.items():

        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)
        metrics[name] = results

        print(name, results)

        if name == "logistic_balanced":
            balanced_pipe = pipe

    # AI-assisted (ChatGPT) - Cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        balanced_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print("\n5-Fold Cross Validation")
    print(f"F1: {scores.mean():.3f} ± {scores.std():.3f}")

    # AI-assisted (ChatGPT) - Fairness check
    predictions = balanced_pipe.predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    report = group_report(
        y_test,
        predictions,
        groups
    )

    print("\nFairness Report")
    print(report.to_string())

    # AI-assisted (ChatGPT) - Leakage experiment
    leakage_features = FEATURES + ["final_bill_raised"]

    Xtr, Xte, ytr, yte = split_data(
        df, leakage_features
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leakage_pipe.fit(Xtr, ytr)

    leakage_results = evaluate(
        leakage_pipe, Xte, yte
    )

    metrics["leakage"] = leakage_results

    print("\nLeakage Experiment")
    print("leakage", leakage_results)

    # AI-assisted (ChatGPT) - Save results
    Path("out").mkdir(exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nResults saved to out/metrics.json")


if __name__ == "__main__":
    main()