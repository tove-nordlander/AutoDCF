import os
from streamlit.testing.v1 import AppTest
APP = os.path.join(os.path.dirname(__file__), "..", "app.py")

def test_default_company_renders():
    at = AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.label == "DCF Base" for m in at.metric)
    assert any("Peers" in m.label for m in at.metric)                     # peer multiples shown at the top

def test_unknown_ticker_shows_error_not_crash():
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.sidebar.text_input[0].set_value("ZZZZNOPE").run()
    assert not at.exception and len(at.error) == 1

def test_financial_company_handled():
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.sidebar.text_input[0].set_value("JPM").run()
    assert not at.exception
