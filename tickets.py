# AI-assisted (ChatGPT) - Task 3
import re
import sys
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score


CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# AI-assisted (ChatGPT) - Text cleaning
def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z0-9 ]", " ", text)

    text = " ".join(text.split())

    return text


# AI-assisted (ChatGPT) - Model creation
def build_text_model():

    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])


# AI-assisted (ChatGPT) - Training and evaluation
def train_and_evaluate(df):

    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ), 3
        )
    }

    return model, metrics, X_test, y_test


# AI-assisted (ChatGPT) - Initial testing
def main():

    df = pd.read_csv("data/tickets.csv")

    model, metrics, X_test, y_test = train_and_evaluate(df)

    print("Total tickets:", len(df))
    print("Training tickets:", len(df) - len(X_test))
    print("Testing tickets:", len(X_test))

    print("Accuracy:", metrics["accuracy"])
    print("Macro F1:", metrics["macro_f1"])

    print("\nText Cleaning Test")

    print(clean_text(" NET not working!!! Since 9AM... "))
    print(clean_text("Bill: Rs.1,250??"))


if __name__ == "__main__":
    main()