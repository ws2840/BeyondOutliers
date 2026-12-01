"""Fixed, sector-relative fundamental signals using only lagged JKP characteristics.

For decision month M, take fundamentals from M-2 and the last known security
symbol from M-1. JKP models public availability; the local archive has no actual
publication timestamps or original data vintages. The extra month is deliberate.
"""
import numpy as np
import pandas as pd

from forecasts.feature_gen_api import DATA_DIR as DATA

FIELDS = ["niq_su", "saleq_su", "cop_at", "oaccruals_at", "netis_at", "niq_at_chg1"]
SCORES = ["surprise", "quality", "balanced", "revision"]


def monthly_scores():
    rows = []
    for path in sorted((DATA / "beta").glob("*.parquet")):
        if path.stem > "2025-11-30":
            break
        ids = ["ticker", "permno", "gvkey", "gsector"]
        data = pd.read_parquet(path, columns=[*ids, *FIELDS])
        ambiguous = data["ticker"].duplicated(keep=False) | data["permno"].duplicated(keep=False)
        data = data.loc[~ambiguous].dropna(subset=ids).copy()
        data["month"] = pd.Period(path.stem, freq="M")
        rows.append(data)
    history = pd.concat(rows, ignore_index=True)
    history[FIELDS] = history[FIELDS].astype(float).replace([np.inf, -np.inf], np.nan)

    # Compare exactly three months apart for the same security and company.
    id_key = ["month", "permno", "gvkey"]
    old = history[id_key + ["niq_su", "saleq_su"]].copy()
    old["month"] = old["month"] + 3
    features = history.merge(old, on=id_key, suffixes=("", "_old"), validate="one_to_one")
    features["d_sue"] = features["niq_su"] - features["niq_su_old"]
    features["d_sales"] = features["saleq_su"] - features["saleq_su_old"]
    values = features[FIELDS + ["d_sue", "d_sales"]].copy()
    values[["oaccruals_at", "netis_at"]] *= -1
    ranks = values.groupby([features.month, features.gsector]).rank(pct=True) - 0.5

    # All specified components must be observed. High scores have a fixed positive sign.
    features["surprise"] = ranks[["niq_su", "saleq_su"]].mean(axis=1, skipna=False)
    quality_fields = ["cop_at", "oaccruals_at", "netis_at", "niq_at_chg1"]
    features["quality"] = ranks[quality_fields].mean(axis=1, skipna=False)
    features["balanced"] = (features["surprise"] + features["quality"]) / 2
    features["revision"] = ranks[["d_sue", "d_sales"]].mean(axis=1, skipna=False)

    # Link the stale fundamentals to the latest already-known historical symbol.
    symbol = history[id_key + ["ticker"]].copy()
    symbol["month"] += 1
    scored = features[id_key + SCORES].copy()
    scored["month"] += 2
    return scored.merge(symbol, on=id_key, validate="one_to_one").dropna()
