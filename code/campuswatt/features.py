"""Feature engineering. The usual-load profile is learned from training rows only (no leakage)."""
import numpy as np
import pandas as pd

FEATURES = ["resid", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend",
            "roll_mean", "roll_std", "diff", "peak_ratio"]


def hour_of_week(idx):
    return idx.dayofweek.values * 24 + idx.hour.values


def build_features(s: pd.Series, cut: int, occupancy: pd.Series | None = None):
    """s: regular series. cut: number of leading rows treated as normal training data.
    occupancy: optional series (same timestamps or nearby) of occupancy counts."""
    how = hour_of_week(s.index)
    tr = pd.DataFrame({"how": how[:cut], "v": s.values[:cut]})
    med = tr.groupby("how")["v"].median()
    mad = tr.groupby("how")["v"].apply(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))
    g_med, floor = float(np.median(s.values[:cut])), 0.05 * float(np.median(s.values[:cut]))
    exp = pd.Series(how).map(med).fillna(g_med).values
    sd = np.maximum(pd.Series(how).map(mad).fillna(floor).values, max(floor, 1e-6))

    step = s.index.to_series().diff().median()
    w_short = max(2, int(round(pd.Timedelta("4h") / step)))
    w_long = max(2 * w_short, int(round(pd.Timedelta("24h") / step)))
    v = s.copy()
    f = pd.DataFrame(index=s.index)
    f["resid"] = (v.values - exp) / sd
    f["hour_sin"] = np.sin(2 * np.pi * s.index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * s.index.hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * s.index.dayofweek / 7)
    f["dow_cos"] = np.cos(2 * np.pi * s.index.dayofweek / 7)
    f["weekend"] = (s.index.dayofweek >= 5).astype(float)
    f["roll_mean"] = v.rolling(w_short).mean()
    f["roll_std"] = v.rolling(w_short).std()
    f["diff"] = v.diff()
    f["peak_ratio"] = v / v.rolling(w_long, min_periods=w_short).mean()
    cols = list(FEATURES)
    if occupancy is not None:
        f["occupancy"] = occupancy.reindex(s.index, method="nearest").ffill().bfill().values
        cols.append("occupancy")
    f = f.bfill().fillna(0.0)
    return f[cols], exp, sd
