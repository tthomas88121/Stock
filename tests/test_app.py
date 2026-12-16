"""Opens every dashboard page in both languages without a browser or the network."""
import pytest
from streamlit.testing.v1 import AppTest

import dashboard_data


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("page", ["overview", "stock", "screen", "perf"])
def test_page_opens(page, lang, monkeypatch):
    def offline(ticker):
        raise RuntimeError("offline")
    monkeypatch.setattr(dashboard_data, "live_prices", offline)
    app = AppTest.from_file("../app.py", default_timeout=60)
    app.query_params["page"] = page
    app.query_params["lang"] = lang
    app.run()
    assert not app.exception
    assert app.title[0].value


def test_watchlist_survives_in_the_address():
    app = AppTest.from_file("../app.py", default_timeout=60)
    app.query_params["watch"] = "2454,2330,nonsense"
    app.run()
    assert app.session_state.watch == ["2454", "2330"]
