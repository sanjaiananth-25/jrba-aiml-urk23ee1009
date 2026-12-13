# Customer Churn Prediction – Model Card

## 1. What the model does

The main aim of this project is to identify customers
who are likely to discontinue their broadband connection
in the upcoming month. This will help the company filter
customers who may need attention and provide suitable
offers to retain them.

## 2. Data

Initially, the dataset contained 621 customer records.
After removing duplicate and invalid records, 600 valid
customer records were obtained. Eight input features
were used for prediction, including monthly fees,
internet speed and support calls.

The dataset was divided into 450 records for training
and 150 records for testing.

## 3. Results

I trained and compared four different machine learning
models to understand their performance.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Baseline | 73.3% | 0% | 0% | 0.000 |
| Logistic Regression | 80% | 75% | 37.5% | 0.500 |
| Balanced Logistic Regression | 68% | 42.9% | 60% | 0.500 |
| Decision Tree | 74.7% | 57.1% | 20% | 0.296 |

I preferred Balanced Logistic Regression because it
successfully identified 24 out of 40 customers who
actually discontinued their connection. This helps
the company identify more customers at risk of leaving.

## 4. Fairness check

I compared the performance of the model for rural
and urban customers. The recall obtained for rural
customers was 50%, whereas urban customers achieved
68.2%. From these results, I understood that the model
performed better for urban customers in identifying
churn and needs further improvement for rural customers.

## 5. Limitations and safe use

The model was trained using a limited dataset of
600 customers. Therefore, its predictions may not
always be accurate. In the future, I would like to
collect more customer data, compare additional machine
learning models and improve prediction precision.

The model should only support customer retention
decisions. Customers should never be penalised based
on predictions alone.