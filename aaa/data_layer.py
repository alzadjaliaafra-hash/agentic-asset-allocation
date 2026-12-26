"""Data layer: real market data for the VPIC asset classes.

Source: Yahoo Finance via yfinance. One pull is frozen to a dated CSV snapshot so that
every evaluation run reads identical numbers. Nothing in this file is typed in by hand
except the policy facts, which are copied from published VPIC documents (see SOURCES).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    "ips": "VPIC Investment Policy Statement, amended 8 December 2026",
    "target": "VPIC target allocation policy adopted 23 June 2026 (vpic.vermont.gov/investment-overview/asset-allocation)",
    "annual_report": "VPIC Annual Report to the Legislature, 15 January 2026",
}

# ---------------------------------------------------------------------------
# Asset classes: target weights are from the published VPIC table (SOURCES['target']).
# 'policy_benchmark' is the index the IPS names for that investment type.
# 'ticker' is the listed fund used here to price it. 'fit' says how close that is:
#   tracks      - the fund tracks the policy benchmark itself
#   close       - same market, slightly different index
#   approximate - the policy benchmark is a private-market index with no free price
#                 series; a listed stand-in is used and will NOT behave like the real asset
# 'premium' is the fixed annual add-on the IPS itself attaches to the benchmark.
# ---------------------------------------------------------------------------
ASSET_CLASSES = {
    "global_equity": {
        "label": "Global Equity", "bucket": "Growth", "target": 0.44,
        "policy_benchmark": "MSCI ACWI IMI", "blend": {"ACWI": 1.0}, "premium": 0.0,
        "fit": "close", "note": "ACWI tracks MSCI ACWI (large and mid cap); the policy index is ACWI IMI, which adds small caps.",
    },
    "private_equity": {
        "label": "Private Equity", "bucket": "Growth", "target": 0.11,
        "policy_benchmark": "Cambridge Private Equity", "blend": {"PSP": 1.0}, "premium": 0.0,
        "fit": "approximate", "note": "No free series for the Cambridge index. PSP holds listed private-equity firms; it is far more volatile than appraised private equity.",
    },
    "private_credit": {
        "label": "Private Credit", "bucket": "Growth", "target": 0.11,
        "policy_benchmark": "CS Leveraged Loan + 2% (spliced)", "blend": {"BKLN": 1.0}, "premium": 0.02,
        "fit": "approximate", "note": "BKLN tracks a leveraged-loan index from a different provider. The +2% is the premium written in the IPS.",
    },
    "non_core_real_assets": {
        "label": "Non-Core Real Assets", "bucket": "Growth", "target": 0.04,
        "policy_benchmark": "NCREIF ODCE + 2%", "blend": {"VNQ": 1.0}, "premium": 0.02,
        "fit": "approximate", "note": "NCREIF ODCE is an appraisal-based private real-estate index. VNQ is listed REITs. The +2% is from the IPS.",
    },
    "core_fixed_income": {
        "label": "Core Fixed Income", "bucket": "Downturn Hedge", "target": 0.19,
        "policy_benchmark": "Bloomberg US Aggregate Bond", "blend": {"AGG": 1.0}, "premium": 0.0,
        "fit": "tracks", "note": "AGG tracks the Bloomberg US Aggregate Bond index.",
    },
    "core_real_assets": {
        "label": "Core Real Assets", "bucket": "Inflation Hedge", "target": 0.09,
        "policy_benchmark": "NCREIF ODCE (core real estate); the IPS also lists infrastructure and farmland",
        "blend": {"VNQ": 0.5, "IGF": 0.5}, "premium": 0.0,
        "fit": "approximate", "note": "Half listed REITs, half listed global infrastructure. No free farmland series. The 50/50 split is this notebook's assumption, not VPIC's.",
    },
    "tips": {
        "label": "TIPS", "bucket": "Inflation Hedge", "target": 0.02,
        "policy_benchmark": "Bloomberg US TIPS", "blend": {"TIP": 1.0}, "premium": 0.0,
        "fit": "tracks", "note": "TIP tracks the Bloomberg US TIPS index.",
    },
}
ASSET_KEYS = list(ASSET_CLASSES)

# Policy facts copied from the published documents.
POLICY_FACTS = {
    "client": "Vermont Pension Investment Commission (VPIC)",
    "assumed_rate_of_return": 0.070,       # SOURCES['annual_report']
    "assumed_inflation": 0.023,            # SOURCES['annual_report']
    "published_expected_return": 0.062,    # SOURCES['target']
    "published_risk": 0.113,               # SOURCES['target']
    "policy_benchmark": {"ACWI": 0.60, "AGG": 0.40},  # 60% MSCI ACWI IMI / 40% Bloomberg US Agg, SOURCES['ips']
    "rebalance_relative_band": 0.20,       # SOURCES['ips']
}

# Market-based indicators for the macro regime agent. All available on Yahoo Finance.
MACRO_TICKERS = {
    "^IRX": "13-week US Treasury bill yield (%)",
    "^TNX": "10-year US Treasury yield (%)",
    "^VIX": "CBOE volatility index",
    "HYG": "US high-yield corporate bond fund (credit risk appetite)",
    "IEF": "7-10 year US Treasury fund",
    "CL=F": "WTI crude oil front-month future",
    "HG=F": "Copper front-month future",
}

PRICE_TICKERS = sorted({t for a in ASSET_CLASSES.values() for t in a["blend"]} | {"ACWI", "AGG"})
ALL_TICKERS = PRICE_TICKERS + list(MACRO_TICKERS)
START = "2010-01-01"


def pull_snapshot(out_dir: str | Path, as_of: str | None = None) -> Path:
    """Download month-end adjusted closes and freeze them to a dated CSV + metadata JSON."""
    import yfinance as yf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    as_of = as_of or dt.date.today().isoformat()
    raw = yf.download(ALL_TICKERS, start=START, end=as_of, interval="1d",
                      auto_adjust=True, progress=False, threads=False)["Close"]
    missing = [t for t in ALL_TICKERS if t not in raw.columns or raw[t].dropna().empty]
    if missing:
        raise RuntimeError(f"No data returned for: {missing}")
    monthly = raw.resample("ME").last()
    # Drop a trailing partial month so every row is a completed month.
    last_full = (pd.Timestamp(as_of).replace(day=1) - pd.Timedelta(days=1)).normalize()
    monthly = monthly.loc[:last_full]
    monthly.index.name = "month_end"
    csv_path = out_dir / f"market_snapshot_{as_of}.csv"
    monthly.round(6).to_csv(csv_path)
    meta = {
        "source": "Yahoo Finance via yfinance (adjusted close, month-end)",
        "pulled_on": as_of,
        "first_month": str(monthly.index[0].date()),
        "last_month": str(monthly.index[-1].date()),
        "tickers": ALL_TICKERS,
        "first_valid": {t: str(monthly[t].first_valid_index().date()) for t in ALL_TICKERS},
        "label": "Real market data. Illustrative use only. Verify before any external use.",
    }
    (out_dir / f"market_snapshot_{as_of}.json").write_text(json.dumps(meta, indent=2))
    return csv_path


def load_snapshot(csv_path: str | Path) -> tuple[pd.DataFrame, dict]:
    csv_path = Path(csv_path)
    prices = pd.read_csv(csv_path, index_col="month_end", parse_dates=True)
    meta = json.loads(csv_path.with_suffix(".json").read_text())
    return prices, meta


def asset_class_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Monthly total returns per asset class over the common history of all stand-ins."""
    tick_ret = prices[PRICE_TICKERS].pct_change()
    out = {}
    for key, spec in ASSET_CLASSES.items():
        r = sum(w * tick_ret[t] for t, w in spec["blend"].items())
        out[key] = r + spec["premium"] / 12.0
    df = pd.DataFrame(out).dropna()
    return df


def benchmark_returns(prices: pd.DataFrame, index: pd.Index | None = None) -> pd.Series:
    """Monthly returns of the IPS policy benchmark (60/40), rebalanced monthly."""
    tick_ret = prices[PRICE_TICKERS].pct_change()
    r = sum(w * tick_ret[t] for t, w in POLICY_FACTS["policy_benchmark"].items()).dropna()
    return r.loc[index] if index is not None else r


def macro_indicators(prices: pd.DataFrame) -> dict:
    """Latest readings and 12-month changes used by the macro regime agent."""
    p = prices
    last, prev12 = p.iloc[-1], p.iloc[-13]
    slope_now = float(last["^TNX"] - last["^IRX"])
    slope_12m = float(prev12["^TNX"] - prev12["^IRX"])
    credit = p["HYG"] / p["IEF"]
    return {
        "as_of": str(p.index[-1].date()),
        "bill_yield_pct": round(float(last["^IRX"]), 2),
        "ten_year_yield_pct": round(float(last["^TNX"]), 2),
        "curve_slope_pct": round(slope_now, 2),
        "curve_slope_12m_ago_pct": round(slope_12m, 2),
        "vix": round(float(last["^VIX"]), 1),
        "vix_5y_median": round(float(p["^VIX"].iloc[-60:].median()), 1),
        "credit_ratio_12m_change_pct": round(float(credit.iloc[-1] / credit.iloc[-13] - 1) * 100, 1),
        "global_equity_12m_return_pct": round(float(last["ACWI"] / prev12["ACWI"] - 1) * 100, 1),
        "oil_12m_change_pct": round(float(last["CL=F"] / prev12["CL=F"] - 1) * 100, 1),
        "copper_12m_change_pct": round(float(last["HG=F"] / prev12["HG=F"] - 1) * 100, 1),
    }


def target_weights() -> pd.Series:
    return pd.Series({k: v["target"] for k, v in ASSET_CLASSES.items()})


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    path = pull_snapshot(out)
    prices, meta = load_snapshot(path)
    rets = asset_class_returns(prices)
    print("snapshot:", path.name, "| months:", len(prices), "| common history:", rets.index[0].date(), "to", rets.index[-1].date(), f"({len(rets)} months)")
    print("first valid:", meta["first_valid"])
    assert abs(target_weights().sum() - 1) < 1e-9
    assert not rets.isna().any().any() and len(rets) >= 120
    ann = pd.DataFrame({"ann_return_%": ((1 + rets).prod() ** (12 / len(rets)) - 1) * 100,
                        "ann_vol_%": rets.std() * np.sqrt(12) * 100}).round(1)
    print(ann)
    print(json.dumps(macro_indicators(prices), indent=1))
