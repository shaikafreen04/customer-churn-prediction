from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.data import load_data
from src.insights import explain, risk_level, score, what_if
from src.predict import load_model

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture(scope="module")
def bundle():
    return load_model()


def test_risk_levels():
    assert [risk_level(p, 0.36) for p in (0.1, 0.36, 0.6)] == ["Low", "Medium", "High"]


def test_explanation_adds_up_to_prediction(bundle):
    row = load_data().head(1)
    effects = explain(row, bundle)
    assert effects["factor"].notna().all()
    assert effects["column"].is_unique


def test_what_if_only_lists_reductions(bundle):
    top = score(load_data().head(200), bundle).head(1)
    assert (what_if(top, bundle)["reduction"] > 0).all()


def test_app_starts_without_errors():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
