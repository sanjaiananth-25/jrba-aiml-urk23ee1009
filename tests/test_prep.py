import prep


# AI-assisted (ChatGPT), Task 1
def test_official_data():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    clean = prep.clean_customers(raw)
    assert raw.equals(before)
    assert len(raw) == 621 and clean.shape == (600, 13)
    assert clean.columns.equals(raw.columns)
    assert clean.index.tolist() == list(range(600))
    assert clean.customer_id.iloc[[0, -1]].tolist() == ["MFN1001", "MFN1609"]
    assert clean.churned.sum() == 158
    assert clean.avg_speed_mbps.isna().sum() == 31
    assert clean.groupby("plan").monthly_fee.mean().round(1).tolist() == [487.5, 688.8, 991.2]
    assert prep.churn_rate_by(clean, "payment_mode").to_dict() == {
        "AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}
    assert prep.churn_rate_by(clean, "support_calls_last_3m").tolist() == [
        17.5, 20.5, 32.4, 33.9, 58.6, 71.4, 66.7]
    assert prep.churn_rate_by(clean, "area_type").tolist() == [27.8, 25.2]


def test_rule_order():
    rows = prep.load_raw("data/customers.csv").head(5).copy()
    rows["customer_id"] = [" a ", "a", "b", "b", "c"]
    rows["churned"] = ["", " yEs ", "No", "Yes", "Yes"]
    rows["tenure_months"] = ["8", "4", "0", "3", "1.5"]
    rows["monthly_fee"] = " Rs 1,099 "
    clean = prep.clean_customers(rows)
    assert clean.customer_id.tolist() == ["a"]
    assert clean.monthly_fee.tolist() == [1099]
    assert clean.churned.tolist() == [1]


def test_command(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    source = Path("data/customers.csv").resolve()
    monkeypatch.chdir(tmp_path)
    assert prep.main([source.as_posix()]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Raw rows: 621", "Clean rows: 600", "Churn rate: 26.3%", "Missing avg_speed_mbps: 31"]
    for name in ["eda.png", "area.png", "customers_clean.csv"]:
        assert (tmp_path / "out" / name).stat().st_size > 0
