# AI-assisted (ChatGPT) - Task 2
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
def main():
    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    X_train, X_test, y_train, y_test = split_data(df)

    print("Total customers:", len(df))
    print("Training customers:", len(X_train))
    print("Testing customers:", len(X_test))
    print("Test churners:", y_test.sum())
    print("Number of features:", len(FEATURES))


if __name__ == "__main__":
    main()