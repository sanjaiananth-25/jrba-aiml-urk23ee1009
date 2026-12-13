# Malligai Fibernet | Customer churn and support tickets

Task 1 checkpoint for Sanjai Ananth (URK23EE1009). Run from this folder with Python 3.10 to 3.13.

## Windows PowerShell

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe prep.py
    .\.venv\Scripts\python.exe -m pytest tests/test_prep.py

With the environment active, use the following commands.

| Command | Purpose | Status |
|---|---|---|
| python prep.py | Clean records and create out/customers_clean.csv, eda.png and area.png in out/ | Cleaning verified. Run charts with matplotlib |
| python train.py | Compare churn models | Planned |
| python tickets.py "net varala" | Route a complaint | Planned |

Compare your results with page 7. Missing speeds must stay missing until the training split.
The original ml_utils.py intentionally contains the starter bugs. Preserve the history for Task 4.
