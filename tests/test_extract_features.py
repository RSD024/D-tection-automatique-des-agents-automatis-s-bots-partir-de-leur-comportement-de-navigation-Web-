import pandas as pd

from extract_features import extract_sessions
from preprocessing import ROOT


def line(second, path, status=200):
    return (f'1.2.3.4 - - [22/Dec/2026:10:00:{second:02d} +0100] '
            f'"GET {path} HTTP/1.1" {status} 10 "-" "test"')


def test_features_match_model_columns():
    out = extract_sessions([line(0, "/a"), line(10, "/a"), line(20, "/b/c.css", 404)])
    columns = pd.read_csv(ROOT / "data" / "processed" / "modele1" / "train.csv", nrows=1).columns[:-1]
    assert set(columns) <= set(out.columns)
    row = out.iloc[0]
    assert row["request_count"] == 3 and row["distinct_paths"] == 2
    assert row["requests_per_minute"] == 9
    assert row["interval_cv"] == 0
