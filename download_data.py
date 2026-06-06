"""
Bybit Historical Data Downloader
==================================
Downloads two datasets for the target date range:

  1. ORDER BOOK — L2 snapshots at ~10ms cadence (500 levels each side)
     Source: https://quote-saver.bycsi.com/orderbook/linear/{SYMBOL}/
     Format: ZIP containing JSONL
     Schema:  {"topic", "type", "ts", "data": {"s", "b": [[px,qty],...], "a": [[px,qty],...]}, "cts"}

  2. TRADES — tick-by-tick public trade executions
     Source: https://public.bybit.com/trading/{SYMBOL}/
     Format: CSV.gz
     Schema:  timestamp, symbol, side, size, price, tickDirection,
              trdMatchID, grossValue, homeNotional, foreignNotional

Both are free, no API key or registration required.

Usage:
    python download_data.py

Output layout:
    data/raw/orderbook/zips/      raw ZIP archives  (keep for reproducibility)
    data/raw/orderbook/jsonl/     extracted JSONL files
    data/raw/trades/gz/           raw CSV.gz archives (keep for reproducibility)
    data/raw/trades/csv/          extracted CSV files
"""

import gzip
import os
import shutil
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import requests
from tqdm import tqdm

# ── Configuration ─────────────────────────────────────────────────────────────

SYMBOL     = "BTCUSDT"
START_DATE = date(2024, 10, 1)
END_DATE   = date(2024, 11, 15)   # inclusive

# Order book archive (Bybit proprietary CDN)
OB_BASE_URL = "https://quote-saver.bycsi.com/orderbook/linear"
OB_ZIP_DIR  = Path("data/raw/orderbook/zips")
OB_JSONL_DIR = Path("data/raw/orderbook/jsonl")

# Trade archive (Bybit public S3)
TR_BASE_URL = "https://public.bybit.com/trading"
TR_GZ_DIR   = Path("data/raw/trades/gz")
TR_CSV_DIR  = Path("data/raw/trades/csv")

# Politeness delay between requests (seconds)
REQUEST_DELAY = 1.5

# ── Helpers ───────────────────────────────────────────────────────────────────

def date_range(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def download_file(url: str, dest: Path, desc: str = "") -> bool:
    """Stream-download url → dest. Returns True on success."""
    try:
        r = requests.get(url, stream=True, timeout=60)
        if r.status_code == 404:
            print(f"    [404] Not found: {url}")
            return False
        r.raise_for_status()

        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True,
            unit_divisor=1024, desc=desc or dest.name, leave=False,
        ) as bar:
            for chunk in r.iter_content(chunk_size=16_384):
                f.write(chunk)
                bar.update(len(chunk))
        return True

    except requests.RequestException as e:
        print(f"    [ERROR] {e}")
        if dest.exists():
            dest.unlink()
        return False


# ── Order Book ────────────────────────────────────────────────────────────────

def ob_paths(d: date):
    date_str = d.strftime("%Y-%m-%d")
    filename = f"{date_str}_{SYMBOL}_ob500.data.zip"
    url      = f"{OB_BASE_URL}/{SYMBOL}/{filename}"
    zip_path = OB_ZIP_DIR / filename
    # Extracted file has same name without .zip
    jsonl_path = OB_JSONL_DIR / filename.replace(".zip", "")
    return url, zip_path, jsonl_path


def download_orderbook(dates):
    OB_ZIP_DIR.mkdir(parents=True, exist_ok=True)
    OB_JSONL_DIR.mkdir(parents=True, exist_ok=True)

    ok, skip, fail = 0, 0, 0
    for d in dates:
        url, zip_path, jsonl_path = ob_paths(d)
        label = d.strftime("%Y-%m-%d")

        if jsonl_path.exists():
            print(f"  [SKIP] {label} orderbook already extracted")
            skip += 1
            continue

        if not zip_path.exists():
            print(f"  Downloading orderbook {label}...")
            if not download_file(url, zip_path, label):
                fail += 1
                continue
            time.sleep(REQUEST_DELAY)

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(OB_JSONL_DIR)
            print(f"  [OK]   {label} orderbook")
            ok += 1
        except zipfile.BadZipFile:
            print(f"  [BAD ZIP] {label} orderbook — removing and skipping")
            zip_path.unlink()
            fail += 1

    return ok, skip, fail


# ── Trades ────────────────────────────────────────────────────────────────────

def tr_paths(d: date):
    # Bybit trade archive uses no separator: BTCUSDT2024-10-01.csv.gz
    date_str  = d.strftime("%Y-%m-%d")
    filename  = f"{SYMBOL}{date_str}.csv.gz"
    url       = f"{TR_BASE_URL}/{SYMBOL}/{filename}"
    gz_path   = TR_GZ_DIR / filename
    csv_path  = TR_CSV_DIR / filename.replace(".csv.gz", ".csv")
    return url, gz_path, csv_path


def download_trades(dates):
    TR_GZ_DIR.mkdir(parents=True, exist_ok=True)
    TR_CSV_DIR.mkdir(parents=True, exist_ok=True)

    ok, skip, fail = 0, 0, 0
    for d in dates:
        url, gz_path, csv_path = tr_paths(d)
        label = d.strftime("%Y-%m-%d")

        if csv_path.exists():
            print(f"  [SKIP] {label} trades already extracted")
            skip += 1
            continue

        if not gz_path.exists():
            print(f"  Downloading trades   {label}...")
            if not download_file(url, gz_path, label):
                fail += 1
                continue
            time.sleep(REQUEST_DELAY)

        try:
            with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            print(f"  [OK]   {label} trades")
            ok += 1
        except (OSError, gzip.BadGzipFile) as e:
            print(f"  [BAD GZ] {label} trades — {e} — removing and skipping")
            gz_path.unlink()
            fail += 1

    return ok, skip, fail


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    dates = list(date_range(START_DATE, END_DATE))
    n = len(dates)
    print(f"Target: {SYMBOL}  {START_DATE} → {END_DATE}  ({n} days)\n")

    # ── Order book
    print("=" * 50)
    print("ORDER BOOK  (quote-saver.bycsi.com)")
    print("=" * 50)
    ob_ok, ob_skip, ob_fail = download_orderbook(dates)

    # ── Trades
    print()
    print("=" * 50)
    print("TRADES  (public.bybit.com)")
    print("=" * 50)
    tr_ok, tr_skip, tr_fail = download_trades(dates)

    # ── Summary
    print()
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"  Order book:  {ob_ok} downloaded, {ob_skip} skipped, {ob_fail} failed")
    print(f"  Trades:      {tr_ok} downloaded, {tr_skip} skipped, {tr_fail} failed")
    print()
    print("Output locations:")
    print(f"  OB JSONL:  {OB_JSONL_DIR.resolve()}")
    print(f"  OB ZIPs:   {OB_ZIP_DIR.resolve()}")
    print(f"  TR CSV:    {TR_CSV_DIR.resolve()}")
    print(f"  TR GZ:     {TR_GZ_DIR.resolve()}")

    total_fail = ob_fail + tr_fail
    if total_fail:
        print(f"\n  WARNING: {total_fail} files failed — re-run to retry.")


if __name__ == "__main__":
    main()
