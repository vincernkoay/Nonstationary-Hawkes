"""Fetch the January 2024 ETH/BTC sample and verify each daily ZIP."""

import csv
import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

BASE = "https://data.binance.vision/data/spot/daily/aggTrades/ETHBTC/"
START_MS = 1704067200000
DAY_MS = 86_400_000


def download(name):
    """Retry network failures. Never use a file that fails verification."""
    for attempt in range(3):
        try:
            with urlopen(BASE + name, timeout=60) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def parse(data, i):
    """Collapse simultaneous records rather than adding arbitrary jitter."""
    rows = csv.reader(io.TextIOWrapper(io.BytesIO(data), encoding="ascii"))
    times = np.fromiter((int(row[5]) for row in rows), dtype=np.int64)
    offset = times - (START_MS + (i - 1) * DAY_MS)
    if not times.size or offset.min() < 0 or offset.max() >= DAY_MS:
        raise ValueError(f"Empty day or timestamp outside UTC day {i}")
    return np.unique(offset) / 1000, len(times)


def day(i):
    name = f"ETHBTC-aggTrades-2024-01-{i:02d}"
    payload = download(name + ".zip")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != download(name + ".zip.CHECKSUM").decode().split()[0]:
        raise ValueError(f"Checksum mismatch for {name}")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        events, n = parse(z.read(name + ".csv"), i)
    return events, (f"2024-01-{i:02d}", n, len(events), digest)


def main():
    with ThreadPoolExecutor(4) as pool:
        days, records = zip(*pool.map(day, range(1, 32)))
    Path("results").mkdir(exist_ok=True)
    with open("results/manifest.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["utc_date", "raw_rows", "distinct_ms", "sha256"])
        writer.writerows(records)
    np.savez_compressed("market.npz", *days[:10])
    np.savez_compressed("extension.npz", *days[10:])
    print(f"Verified {len(days)} archives, {sum(map(len,days)):,} events.")


if __name__ == "__main__":
    main()
