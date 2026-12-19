"""Ekta table chena.

  python src/data/look.py claims                    protita column: type, faka %, koto rokom man, udahoron
  python src/data/look.py claims --by claim_type    column-er protita man-e fraud koto %
"""
import sys
from pathlib import Path

import pandas as pd

HISTORY = Path(__file__).resolve().parents[2] / "data" / "history"


def read(table):
    return pd.read_csv(HISTORY / f"{table}.csv", low_memory=False)


def summary(df):
    return pd.DataFrame({
        "type": df.dtypes.astype(str),
        "missing_%": (df.isna().mean() * 100).round(1),
        "unique": df.nunique(),
        "udahoron": [str(df[c].dropna().iloc[0])[:28] if df[c].notna().any() else "" for c in df],
    })


def add_target(df):
    """Target (is_fraud): investigation-e fraud proman hole 1, noile 0."""
    inv = read("investigations")
    fraud_ids = inv.loc[inv["investigation_status"] == "FRAUD_CONFIRMED", "claim_id"]
    return df.assign(is_fraud=df["claim_id"].isin(fraud_ids).astype(int))


def fraud_by(df, column):
    key = df[column]
    if pd.api.types.is_numeric_dtype(key) and key.nunique() > 12:
        key = pd.qcut(key, 5, duplicates="drop")          # sonkhya hole 5 bhag
    g = add_target(df).groupby(key.astype(object).where(key.notna(), "(faka)"))["is_fraud"]
    out = g.agg(claim="size", fraud="sum", fraud_pct="mean")
    out["fraud_pct"] = (out["fraud_pct"] * 100).round(1)
    return out.sort_values("claim", ascending=False).head(15)


if __name__ == "__main__":
    table = sys.argv[1]
    data = read(table)
    if "--by" in sys.argv:
        if table != "claims":
            sys.exit("--by shudhu claims table-e kaj kore")
        print(fraud_by(data, sys.argv[sys.argv.index("--by") + 1]).to_string())
    else:
        print(f"{table}: {len(data):,} row, {data.shape[1]} column, hubohu duplicate row {data.duplicated().sum():,}\n")
        print(summary(data).to_string())
