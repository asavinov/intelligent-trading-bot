"""Tests for the AssetFeed downloader. The API is mocked, no network or real key is used."""
import io
import json
from datetime import date, timedelta
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from itb.common.types import Venue
from itb.common.utils import merge_data_sources
from itb.inputs import collector_assetfeed, get_collector_functions, get_download_functions

# Seven days which end the day before yesterday: the data arrives with a delay
LAST_DAY = date.today() - timedelta(days=2)
DAYS = [LAST_DAY - timedelta(days=i) for i in range(6, -1, -1)]

VALUES = {"mentions": [100, 110, 120, 130, 140, 150, 160], "index": [40, 45, 50, 55, 60, 65, 70]}


@pytest.fixture
def api(monkeypatch):
    """Replace the HTTP call with a fake which records the requests."""
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        kind = parse_qs(urlparse(request.full_url).query)["kind"][0]
        series = [{"date": day.isoformat(), "value": value} for day, value in zip(DAYS, VALUES[kind])]
        return io.BytesIO(json.dumps({"success": True, "data": {"series": series}, "meta": None}).encode())

    monkeypatch.setattr(collector_assetfeed, "urlopen", fake_urlopen)
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    return requests


def make_config(tmp_path, **kwargs):
    return {"time_column": "timestamp", "data_folder": str(tmp_path), **kwargs}


SOURCES = [{"folder": "bitcoin", "file": "assetfeed"}]


def read_result(tmp_path):
    return pd.read_csv(tmp_path / "bitcoin" / "assetfeed.csv", parse_dates=["timestamp"], date_format="ISO8601")


def test_venue_has_downloader_only():
    assert get_download_functions(Venue("assetfeed")) is collector_assetfeed.download_klines
    with pytest.raises(NotImplementedError):
        get_collector_functions(Venue.ASSETFEED)


def test_download_stores_seven_days(tmp_path, api):
    collector_assetfeed.download_klines(make_config(tmp_path), SOURCES)

    df = read_result(tmp_path)
    assert list(df.columns) == ["timestamp", "mentions", "sentiment"]
    assert [ts.date() for ts in df["timestamp"]] == DAYS
    assert list(df["mentions"]) == VALUES["mentions"]
    assert list(df["sentiment"]) == VALUES["index"]

    assert len(api) == 2
    for request in api:
        url = urlparse(request.full_url)
        params = parse_qs(url.query)
        assert url.netloc + url.path == "api.assetfeed.com/api/v2/get_chart_data"
        assert params["class"] == ["crypto"]
        assert params["identifier"] == ["bitcoin"]
        assert params["days"] == ["7"]
        assert request.get_header("Authorization") == "Bearer test-key"
        assert "test-key" not in request.full_url


def test_new_values_are_appended_to_existing_file(tmp_path, api):
    (tmp_path / "bitcoin").mkdir()
    older = DAYS[0] - timedelta(days=1)
    pd.DataFrame({
        "timestamp": pd.to_datetime([older, DAYS[0]], utc=True),
        "mentions": [1.0, 2.0],
        "sentiment": [3.0, 4.0],
    }).to_csv(tmp_path / "bitcoin" / "assetfeed.csv", index=False)

    collector_assetfeed.download_klines(make_config(tmp_path), SOURCES)

    df = read_result(tmp_path)
    assert [ts.date() for ts in df["timestamp"]] == [older] + DAYS
    assert list(df["mentions"]) == [1.0] + VALUES["mentions"]  # The overlapping day is replaced


def test_download_max_rows(tmp_path, api):
    collector_assetfeed.download_klines(make_config(tmp_path, download_max_rows=3), SOURCES)

    assert [ts.date() for ts in read_result(tmp_path)["timestamp"]] == DAYS[-3:]


def test_merge_with_price_data(tmp_path, api):
    collector_assetfeed.download_klines(make_config(tmp_path), SOURCES)

    # Price data is longer and goes up to yesterday
    index = pd.date_range(DAYS[0] - timedelta(days=3), LAST_DAY + timedelta(days=1), freq="1D", tz="UTC")
    prices = pd.DataFrame({"timestamp": index, "close": range(len(index))})
    data_sources = [
        {"column_prefix": "", "df": prices},
        {"column_prefix": "af", "df": read_result(tmp_path)},
    ]

    df = merge_data_sources(data_sources, "timestamp", "1D", False)

    assert df.index[-1].date() == LAST_DAY
    assert df["af_sentiment"].tail(7).tolist() == VALUES["index"]
    assert df["af_sentiment"].head(3).isna().all()


def test_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ASSETFEED_API_KEY"):
        collector_assetfeed.download_klines(make_config(tmp_path), SOURCES)


def test_api_error_is_reported(tmp_path, api, monkeypatch):
    def fail(request, timeout):
        body = b'{"success": false, "error": {"code": "some_error", "message": "Request refused"}}'
        raise HTTPError(request.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))

    monkeypatch.setattr(collector_assetfeed, "urlopen", fail)

    with pytest.raises(RuntimeError, match="HTTP 429.*Request refused"):
        collector_assetfeed.download_klines(make_config(tmp_path), SOURCES)
    assert not (tmp_path / "bitcoin").exists()


def test_empty_series_stores_nothing(tmp_path, api, monkeypatch):
    def empty(request, timeout):
        return io.BytesIO(b'{"success": true, "data": {"series": []}, "meta": null}')

    monkeypatch.setattr(collector_assetfeed, "urlopen", empty)

    collector_assetfeed.download_klines(make_config(tmp_path), SOURCES)

    assert not (tmp_path / "bitcoin").exists()
