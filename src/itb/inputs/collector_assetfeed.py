import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

"""
Download daily mention counts and sentiment index from AssetFeed (https://assetfeed.com/market-data/api)
"""

API_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
DAYS = 7  # Days requested on each run

# Column name in the output file for each kind of series
COLUMNS = {"mentions": "mentions", "index": "sentiment"}


def fetch_series(api_key: str, asset_class: str, identifier: str, kind: str) -> list:
    """Return a list of {"date": ..., "value": ...} records, one per UTC day."""
    query = urlencode({"class": asset_class, "identifier": identifier, "kind": kind, "days": DAYS})
    request = Request(
        f"{API_URL}?{query}",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "intelligent-trading-bot"},
    )

    try:
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except HTTPError as e:
        raise RuntimeError(
            f"AssetFeed request for '{identifier}' ({kind}) failed with HTTP {e.code}: "
            f"{e.read().decode('utf-8', errors='replace')}"
        ) from e

    if not payload.get("success"):
        raise RuntimeError(f"AssetFeed request for '{identifier}' ({kind}) failed: {payload.get('error')}")

    return payload["data"]["series"]


def series_to_df(series: dict, time_column: str) -> pd.DataFrame:
    """Combine the series of all kinds into one data frame with one row per day."""
    columns = {}
    for kind, records in series.items():
        columns[COLUMNS[kind]] = pd.Series(
            [record["value"] for record in records],
            index=pd.to_datetime([record["date"] for record in records], utc=True),
            dtype="float64",
        )

    df = pd.DataFrame(columns).sort_index()
    df.index.name = time_column
    return df.reset_index()


def download_klines(config, data_sources):
    """
    Download the latest days for each data source and append them to the local file.

    The folder of a data source is the AssetFeed identifier (for example, "bitcoin").
    """
    api_key = os.environ.get("ASSETFEED_API_KEY")
    if not api_key:
        raise ValueError("Set the ASSETFEED_API_KEY environment variable to use the assetfeed venue.")

    time_column = config["time_column"]
    data_path = Path(config["data_folder"])
    download_max_rows = config.get("download_max_rows", 0)

    for ds in data_sources:
        identifier = ds.get("folder")
        if not identifier:
            print(f"ERROR. Folder is not specified.")
            continue

        file = ds.get("file") or identifier
        asset_class = ds.get("asset_class", "crypto")

        print(f"Start downloading '{identifier}' ...")

        series = {kind: fetch_series(api_key, asset_class, identifier, kind) for kind in COLUMNS}
        df = series_to_df(series, time_column)
        if df.empty:
            print(f"WARNING. No data received for '{identifier}'. Nothing stored.")
            continue

        file_path = data_path / identifier
        file_path.mkdir(parents=True, exist_ok=True)  # Ensure that folder exists
        file_name = (file_path / file).with_suffix(".csv")

        if file_name.is_file():
            old_df = pd.read_csv(file_name)
            old_df[time_column] = pd.to_datetime(old_df[time_column], format="ISO8601", utc=True)
            df = pd.concat([old_df, df])
            df = df.drop_duplicates(subset=[time_column], keep="last")  # New values replace old ones

        df = df.sort_values(by=time_column)

        # Limit the saved size by only the latest rows
        if download_max_rows:
            df = df.tail(download_max_rows)

        df.to_csv(file_name, index=False)

        print(f"Finished downloading '{identifier}'. Stored {len(df)} rows in '{file_name}'")
