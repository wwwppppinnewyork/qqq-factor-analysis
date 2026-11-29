"""Rebuild the report dataset from its bundled inputs (default or --offline).
Use --refresh NEW_DIRECTORY to download and publish an independent data snapshot.
"""
# %% setup
import argparse
import io
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running cells interactively
    ROOT = Path.cwd() if (Path.cwd() / "qqq_dataset").exists() else Path.cwd().parent
RAW = ROOT / "qqq_dataset" / "raw_qqq"
OUT = ROOT / "qqq_dataset" / "qqq_spy_ff_monthly_crisis.csv"
REPORT_START, REPORT_END = "199905", "202609"

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
ZIPS = {"ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
        "mom": "F-F_Momentum_Factor_CSV.zip",
        "ind10": "10_Industry_Portfolios_CSV.zip"}
# The three source files contain monthly tabular data, not large binary assets.
MAX_ZIP_BYTES = 8 * 1024 * 1024
MAX_CSV_BYTES = 32 * 1024 * 1024
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"]
LONG = {"R_QQQ": "qqq_return", "R_SPY": "spy_return", "EX_QQQ": "qqq_excess_return",
        "EX_SPY": "spy_excess_return", "SPREAD": "qqq_minus_spy_return",
        "MKT": "market_excess_return", "SMB": "size_factor_smb", "HML": "value_factor_hml",
        "RMW": "profitability_factor_rmw", "CMA": "investment_factor_cma",
        "MOM": "momentum_factor_mom", "RF": "risk_free_rate", "R_HITEC": "hitech_industry_return",
        "TECH": "hitech_industry_excess_return", "PAST24": "market_past24_return", "CRISIS": "Crisis"}


def read_french_monthly(zip_bytes):
    """Read the first monthly block (value-weighted returns for the industry file)."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        members = [info for info in z.infolist() if info.filename.lower().endswith(".csv")]
        if len(members) != 1 or members[0].file_size > MAX_CSV_BYTES:
            raise ValueError("Expected a single French CSV within the size limit")
        with z.open(members[0]) as member:
            contents = member.read(MAX_CSV_BYTES + 1)
    if len(contents) > MAX_CSV_BYTES:
        raise ValueError("French CSV exceeds the size limit")
    lines = iter(contents.decode("latin-1").splitlines())
    header = next(line for line in lines if line.lstrip().startswith(","))
    body = []
    for line in lines:
        month = line.split(",", 1)[0].strip()
        if len(month) != 6 or not month.isdigit():
            break
        body.append(line)
    df = pd.read_csv(io.StringIO("\n".join([header] + body)), skipinitialspace=True)
    df.columns = ["ym"] + [c.strip() for c in df.columns[1:]]
    df["ym"] = df["ym"].astype(str)
    df = df.set_index("ym").apply(pd.to_numeric, errors="raise")
    validate_month_index(df, "French series")
    return df.where(df > -99.99)  # French missing value codes


def download_french(name):
    with urllib.request.urlopen(FRENCH + name, timeout=60) as response:
        payload = response.read(MAX_ZIP_BYTES + 1)
    if len(payload) > MAX_ZIP_BYTES:
        raise ValueError(f"Download exceeds size limit: {name}")
    return read_french_monthly(payload)


def fetch(raw):
    """Download only into the staging directory supplied by refresh()."""
    import yfinance as yf

    ff5 = download_french(ZIPS["ff5"])
    mom = download_french(ZIPS["mom"])
    ind = download_french(ZIPS["ind10"])[["HiTec"]]
    ff5.join(mom[["Mom"]], how="inner").to_csv(raw / "ff5_mom_full.csv")
    ind.to_csv(raw / "ff_industry10_hitec_vw.csv")

    daily = yf.download(["QQQ", "SPY"], start="1999-03-01",
                        auto_adjust=True, progress=False)["Close"][["QQQ", "SPY"]]
    if daily.empty or daily.index.hasnans or not daily.index.is_unique:
        raise ValueError("Missing or duplicate Yahoo trading dates")
    daily = daily.sort_index()
    # Select the actual last trading row, preserving a missing close on that row.
    monthly = daily.groupby(daily.index.strftime("%Y%m")).tail(1).copy()
    monthly.index = monthly.index.strftime("%Y%m")
    monthly.index.name = "ym"
    last_closed = (pd.Timestamp.today().to_period("M") - 1).strftime("%Y%m")
    monthly.loc[:last_closed].round(4).to_csv(raw / "qqq_spy_adjclose_monthly.csv")


def validate_month_index(df, source):
    if (df.empty or not df.index.is_unique or not df.index.is_monotonic_increasing
            or not df.index.str.fullmatch(r"[0-9]{6}").all()):
        raise ValueError(f"{source}: expected unique, ordered YYYYMM months")
    pd.to_datetime(df.index, format="%Y%m", errors="raise")


def monthly_index(start, end):
    return pd.period_range(start, end, freq="M").strftime("%Y%m")


def clean(ff, px, hi, *, pinned=False):
    for source, frame in [("factors", ff), ("prices", px), ("industry", hi)]:
        validate_month_index(frame, source)

    end = REPORT_END if pinned else min(ff.index[-1], hi.index[-1])
    if end < REPORT_END:
        raise ValueError(f"Factor coverage ends before the report endpoint {REPORT_END}")
    # The bundled March QQQ quote is missing. New vintages may include it.
    first_price = "199904"
    if not pinned and "199903" in px.index and px.loc["199903", ["QQQ", "SPY"]].notna().all():
        first_price = "199903"
    prices = px[["QQQ", "SPY"]].reindex(monthly_index(first_price, end))
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError(f"Need positive finite QQQ and SPY closes for every month from {first_price} to {end}")

    ret = (100 * prices.pct_change(fill_method=None)).iloc[1:]
    df = (ret.rename(columns={"QQQ": "R_QQQ", "SPY": "R_SPY"})
          .join(ff[FACTORS]).join(hi[["HiTec"]])
          .rename(columns={"Mkt-RF": "MKT", "Mom": "MOM", "HiTec": "R_HITEC"}))
    if not np.isfinite(df).all().all():
        raise ValueError("Missing or non-finite values in monthly returns or factors")
    df["EX_QQQ"] = df["R_QQQ"] - df["RF"]
    df["EX_SPY"] = df["R_SPY"] - df["RF"]
    df["SPREAD"] = df["R_QQQ"] - df["R_SPY"]
    df["TECH"] = df["R_HITEC"] - df["RF"]
    return df


def indicators(df, market):
    """Trailing total market return and its negative full-sample z-score for the report."""
    validate_month_index(market, "market history")
    first = pd.Period(df.index[0], freq="M") - 24
    history = market.reindex(monthly_index(first, df.index[-1]))
    if not np.isfinite(history).all() or (history <= -100).any():
        raise ValueError("Incomplete monthly market history for the 24-month crisis indicator")
    log_r = np.log1p(history / 100)
    past24 = (100 * np.expm1(log_r.rolling(24).sum().shift(1).loc[df.index]))
    df["PAST24"] = past24.round(4)
    df["CRISIS"] = (-(past24 - past24.mean()) / past24.std()).round(4)
    if not np.isfinite(df).all().all():
        raise ValueError("Undefined returns or crisis indicators")
    return df


def build_dataset(raw, *, pinned):
    def read_csv(name):
        return pd.read_csv(raw / name, dtype={"ym": str}).set_index("ym")

    if pinned:
        ff = pd.concat([read_csv("ff5_mom_199903_200206.csv"), read_csv("ff5_mom_200207_202609.csv")])
        with (raw / ZIPS["ff5"]).open("rb") as source:
            zipped = source.read(MAX_ZIP_BYTES + 1)
        if len(zipped) > MAX_ZIP_BYTES:
            raise ValueError("Bundled market history exceeds size limit")
        market = read_french_monthly(zipped)
    else:
        ff = read_csv("ff5_mom_full.csv")
        market = ff
    px = read_csv("qqq_spy_adjclose_monthly.csv")
    hi = read_csv("ff_industry10_hitec_vw.csv")
    df = clean(ff, px, hi, pinned=pinned)
    df = indicators(df, market["Mkt-RF"] + market["RF"])
    print(f"Sample {df.index[0]}-{df.index[-1]}, n = {len(df)}")
    print(f"cor(EX_SPY, MKT) = {df['EX_SPY'].corr(df['MKT']):.3f}, "
          f"sd ratio = {df['EX_SPY'].std() / df['MKT'].std():.3f}")
    zero = df.index[df[["R_QQQ", "R_SPY"]].eq(0).any(axis=1)].tolist()
    if zero:
        print("Flag: exactly-zero returns (possible stale price):", zero)
    print(f"Crisis available for {df['CRISIS'].count()} months; "
          f"bear months (Past24 < 0): {df['PAST24'].lt(0).sum()}")
    out = df[list(LONG)].rename(columns=LONG)
    out.insert(0, "month_end_date", pd.to_datetime(out.index, format="%Y%m") + pd.offsets.MonthEnd(0))
    out.index.name = "year_month"
    return out.round(4)


def refresh(destination):
    destination = Path(destination).expanduser().absolute()
    if os.path.lexists(destination):
        raise FileExistsError(f"Snapshot destination already exists: {destination}")
    if destination.resolve().is_relative_to(RAW.parent.resolve()):
        raise ValueError("Choose a snapshot destination outside the bundled report data directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".qqq-refresh-") as temp:
        snapshot = Path(temp) / "snapshot"
        raw = snapshot / "raw_qqq"
        raw.mkdir(parents=True)
        fetch(raw)
        build_dataset(raw, pinned=False).to_csv(snapshot / OUT.name)
        if os.path.lexists(destination):
            raise FileExistsError(f"Snapshot destination already exists: {destination}")
        snapshot.rename(destination)
    print("Saved", destination / OUT.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="rebuild from the bundled raw files (default)")
    mode.add_argument("--refresh", type=Path, metavar="NEW_DIRECTORY", help="publish a separate live snapshot")
    args = parser.parse_args(argv)
    if args.refresh is not None:
        refresh(args.refresh)
    else:
        report = build_dataset(RAW, pinned=True)
        with tempfile.TemporaryDirectory(dir=OUT.parent) as temp:
            pending = Path(temp) / OUT.name
            report.to_csv(pending)
            pending.replace(OUT)
        print("Saved", OUT)


# %% run
if __name__ == "__main__":
    main(None if "__file__" in globals() else [])
