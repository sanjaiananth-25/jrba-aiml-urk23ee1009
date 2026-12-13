# AI-assisted (ChatGPT) - Task 2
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

    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)

        print(name, results)


if __name__ == "__main__":
    main()