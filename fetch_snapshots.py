"""Recreate the six bounded MTA station/year extracts. No API key required."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from urllib.parse import urlencode
from pathlib import Path
import csv
import io

STATIONS = {459: "40 St-Lowery St (7)", 61: "50 St (D)", 602: "14 St-Union Sq (4,5,6,L,N,Q,R,W)"}
DATASETS = {2024:"wujg-7c2s", 2025:"5wq4-mkjj"}
SNAPSHOT = Path(__file__).parent/"dataset"/"mta_station_hours.csv"

def retrieve(station_year):
    station, year = station_year
    q = {"$select":"transit_timestamp,sum(ridership) as passenger_count",
         "$where":f"station_complex_id = '{station}' AND transit_mode = 'subway' AND transit_timestamp >= '{year}-04-01T00:00:00' AND transit_timestamp < '{year}-11-01T00:00:00'",
         "$group":"transit_timestamp", "$order":"transit_timestamp", "$limit":10000}
    url = f"https://data.ny.gov/resource/{DATASETS[year]}.csv?" + urlencode(q)
    with urlopen(url, timeout=120) as r:
        rows=list(csv.DictReader(io.StringIO(r.read().decode())))
    if not 4000 <= len(rows) < 10000 or set(rows[0]) != {"transit_timestamp","passenger_count"}:
        raise ValueError(f"Unexpected result for {station}/{year}: {len(rows)} rows")
    print(station,year,len(rows),flush=True)
    return [(station,year,r["transit_timestamp"],r["passenger_count"]) for r in rows]

def main():
    jobs=[(station,year) for station in STATIONS for year in DATASETS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        blocks=list(pool.map(retrieve,jobs))
    with SNAPSHOT.open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["station_id","year","transit_timestamp","passenger_count"])
        for block in blocks: writer.writerows(block)

if __name__ == "__main__": main()
