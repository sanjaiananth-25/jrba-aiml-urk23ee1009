from sklearn.metrics import confusion_matrix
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


# AI-assisted (ChatGPT) - Identify important words
def top_words(model, category, n=5):

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["nb"]

    words = vectorizer.get_feature_names_out()

    index = list(classifier.classes_).index(category)

    probabilities = classifier.feature_log_prob_[index]

    ranked = sorted(
        zip(words, probabilities),
        key=lambda item: (-item[1], item[0])
    )

    return [str(word) for word, score in ranked[:n]]


# AI-assisted (ChatGPT) - Predict complaint
def predict_ticket(model, text, min_confidence=0.5):

    probabilities = model.predict_proba([text])[0]

    index = probabilities.argmax()

    confidence = float(probabilities[index])

    category = str(model.classes_[index])

    if confidence < min_confidence:
        category = "needs_human"

    return category, round(confidence, 2)


# AI-assisted (ChatGPT) - Report analysis
def generate_report():

    df = pd.read_csv("data/tickets.csv")

    model, metrics, X_test, y_test = train_and_evaluate(df)

    predictions = model.predict(X_test)

    print("Accuracy:", metrics["accuracy"])
    print("Macro F1:", metrics["macro_f1"])

    print("\nConfusion Matrix")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CATEGORIES
    )

    print(pd.DataFrame(
        matrix,
        index=CATEGORIES,
        columns=CATEGORIES
    ).to_string())

    print("\nTop 5 Words")

    for category in CATEGORIES:
        print(category, top_words(model, category))

    print("\nIncorrect Predictions")

    for text, actual, predicted in zip(
        X_test, y_test, predictions
    ):
        if actual != predicted:
            print("\nTicket:", text)
            print("Actual:", actual)
            print("Predicted:", predicted)


def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    if not argv or not " ".join(argv).strip():
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    text = " ".join(argv)

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()

    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(model, text)

    if category == "needs_human":
        print(
            f"{category} ({probability:.2f})"
            " - send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())