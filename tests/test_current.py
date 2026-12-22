from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from streamlit.testing.v1 import AppTest

from feature_selection import REDUNDANT_COLUMNS
from preprocessing import clean_dataset, load_raw, split_train_test
from train import build_pipeline

ROOT = Path(__file__).resolve().parents[1]


def test_redundant_columns_removed():
    df = clean_dataset(load_raw())
    assert not set(REDUNDANT_COLUMNS) & set(df.columns)
    assert df.isna().sum().sum() == 0


def test_split_has_no_shared_rows():
    df = clean_dataset(load_raw())
    train, test = split_train_test(df)
    assert not set(train.index) & set(test.index)
    assert len(train) + len(test) == len(df)


def test_pipeline_learns_bots():
    train, test = split_train_test(clean_dataset(load_raw()))
    features = [c for c in train.columns if c not in ("label", "profile")]
    model = build_pipeline(
        RandomForestClassifier(n_estimators=20, random_state=42),
        ["request_count", "requests_per_minute"],
    )
    model.fit(train[features], train["label"])
    assert model.score(test[features], test["label"]) > 0.95


def test_app_pages_open():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
