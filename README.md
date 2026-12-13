# Malligai Fibernet – AI and ML Project

## Overview

This project uses machine learning to predict customer
churn and classify broadband support complaints written
in English and Tanglish.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Pytest

## Installation

```bash
python -m venv .venv
```

Activate the virtual environment and install dependencies.

```bash
pip install -r requirements.txt
```

## Commands

| Command | Purpose |
|---|---|
| `python prep.py` | Clean customer data and generate charts |
| `python train.py` | Train and evaluate churn prediction models |
| `python tickets.py "Net not working"` | Classify a customer complaint |

## Testing

```bash
python -m pytest -v
```

## Project Features

- Customer data cleaning
- Exploratory data analysis
- Customer churn prediction
- Cross-validation
- Fairness analysis
- Data leakage detection
- NLP-based complaint classification
- Human assistance for uncertain predictions

## Author

Sanjai Ananth  
URK23EE1009  
Karunya Institute of Technology and Sciences