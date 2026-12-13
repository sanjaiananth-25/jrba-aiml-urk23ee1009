import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(
        prep.load_raw("data/customers.csv")
    )


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text(
        "Net NOT working!!"
    ) == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)

    model = train.DummyClassifier(
        strategy="most_frequent"
    )

    pipe = train.build_pipeline(model).fit(
        X_train, y_train
    )

    assert train.evaluate(
        pipe, X_test, y_test
    )["accuracy"] == 0.733

# AI-assisted (ChatGPT) - Threshold boundary test
def test_custom_threshold():
    assert ml_utils.apply_threshold(
        [0.30, 0.29], 0.30
    ) == [1, 0]
    # AI-assisted (ChatGPT) - Label encoding tests
def test_encode_labels():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_invalid_label():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])
        # AI-assisted (ChatGPT) - Data leakage test
def test_split_and_scale():

    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    X_train, X_test, y_train, y_test, scaler = (
        ml_utils.split_and_scale(X, y)
    )

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert sum(y_test) == 3

    assert scaler.n_samples_seen_ == 30

    assert X_train.mean(axis=0).tolist() == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )
    # AI-assisted (ChatGPT) - Confusion matrix test
def test_confusion_counts():

    actual = [1, 0, 1, 1, 0, 0, 1, 0]
    predicted = [1, 0, 0, 1, 1, 0, 0, 0]

    result = ml_utils.confusion_counts(
        actual, predicted
    )

    assert result == (3, 1, 2, 2)
    # AI-assisted (ChatGPT) - Precision and recall tests
def test_precision_zero_division():

    result = ml_utils.precision_recall(
        [1, 1, 0],
        [0, 0, 0]
    )

    assert result == (0.0, 0.0)


def test_recall_zero_division():

    result = ml_utils.precision_recall(
        [0, 0, 0],
        [1, 0, 1]
    )

    assert result == (0.0, 0.0)


def test_precision_recall_normal():

    actual = [1, 0, 1, 1, 0, 0, 1, 0]
    predicted = [1, 0, 0, 1, 1, 0, 0, 0]

    result = ml_utils.precision_recall(
        actual, predicted
    )

    assert result == (0.667, 0.5)
    # AI-assisted (ChatGPT) - F1 score tests
def test_f1_harmonic_mean():

    assert ml_utils.f1(1.0, 0.5) == 0.667


def test_f1_normal():

    assert ml_utils.f1(0.667, 0.5) == 0.572


def test_f1_zero():

    assert ml_utils.f1(0, 0) == 0.0