"""Download a reproducible, bounded station-level slice of NYC Open Data."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import csv
import io

SOURCE = "https://data.ny.gov/resource/wujg-7c2s.csv"
DATA = Path(__file__).parent / "dataset/mta_459_hourly.csv"
PARAMS = {
    "$select": "transit_timestamp,sum(ridership) as passenger_count",
    "$where": "station_complex_id = '459' AND transit_mode = 'subway' AND transit_timestamp >= '2024-04-01T00:00:00' AND transit_timestamp < '2024-11-01T00:00:00'",
    "$group": "transit_timestamp",
    "$order": "transit_timestamp",
    "$limit": 10000,
}

def download():
    with urlopen(SOURCE + "?" + urlencode(PARAMS), timeout=120) as response:
        raw = response.read()
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    if not rows or len(rows) >= 10000 or set(rows[0]) != {"transit_timestamp", "passenger_count"}:
        raise ValueError("Incomplete or unexpected data response")
    return raw

if __name__ == "__main__":
    raw = download()
    DATA.write_bytes(raw)
    print(f"Saved {DATA.name}: {len(raw)} bytes")
