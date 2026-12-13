"""Prepare Malligai Fibernet customer records. Run from the repository root."""
import argparse
from pathlib import Path
import sys

import pandas as pd


# AI-assisted (ChatGPT), Task 1
def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    # R1-R3. Work on a copy so the export can still be inspected.
    df = raw.copy()
    for column in df:
        df[column] = df[column].str.strip()
    for column in ("plan", "area_type"):
        df[column] = df[column].str.title()
    fee = df["monthly_fee"].str.replace("Rs", "", regex=False)
    df["monthly_fee"] = fee.str.replace(",", "", regex=False).astype(int)

    # R4-R6. Remove unknown outcomes before choosing the first record.
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)
    df = df.drop_duplicates("customer_id", keep="first")
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df.loc[(tenure >= 1) & (tenure % 1 == 0)].copy()
    df["tenure_months"] = tenure.loc[df.index].astype(int)

    # R7-R8. The model will learn the replacement for missing speeds later.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")
    for column in ("outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"):
        df[column] = df[column].astype(int)
    return df.reset_index(drop=True)


def churn_rate_by(df, column):
    return df.groupby(column, sort=True)["churned"].mean().mul(100).round(1)


# AI-assisted (ChatGPT), Task 1
def save_charts(df, out):
    from matplotlib.figure import Figure

    def draw(ax, column, title, color):
        rates = churn_rate_by(df, column)
        bars = ax.bar(rates.index.astype(str), rates, color=color, width=0.66)
        ax.set(title=title, ylabel="Churn (%)", ylim=(0, 100))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.bar_label(bars, fmt="%.1f%%", padding=4)

    fig = Figure(figsize=(12, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2)
    draw(left, "payment_mode", "Payment method", "#176B75")
    draw(right, "support_calls_last_3m", "Support calls in the last 3 months", "#345991")
    fig.savefig(out / "eda.png", dpi=160)
    extra = Figure(figsize=(5, 4), layout="constrained")
    draw(extra.subplots(), "area_type", "Churn by area type", "#176B75")
    extra.savefig(out / "area.png", dpi=160)


# AI-assisted (ChatGPT), Task 1
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="data/customers.csv")
    raw = load_raw(parser.parse_args(argv).path)
    clean = clean_customers(raw)
    out = Path("out")
    out.mkdir(exist_ok=True)
    clean.to_csv(out / "customers_clean.csv", index=False)
    save_charts(clean, out)
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {100 * clean['churned'].mean():.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
