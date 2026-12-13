"""Load a building-level electricity CSV and turn it into a clean, regular time series."""
import numpy as np
import pandas as pd

TIME_HINTS = ("timestamp", "datetime", "date_time", "time", "date")
POWER_HINTS = ("power", "kw", "watt", "load", "energy", "consumption", "value")


def _parse_time(col: pd.Series, utc_offset: float = 5.5) -> pd.Series:
    if pd.api.types.is_numeric_dtype(col):  # unix epoch (UTC) in seconds or milliseconds
        unit = "ms" if col.dropna().median() > 1e11 else "s"
        t = pd.to_datetime(col, unit=unit, errors="coerce")
        return t + pd.Timedelta(hours=utc_offset)  # shift to local time (5.5 = India), so hour-of-day is right
    return pd.to_datetime(col, errors="coerce")


def detect_columns(df: pd.DataFrame, time_col: str = "", power_col: str = ""):
    lower = {c.lower().strip(): c for c in df.columns}
    if not time_col:
        time_col = next((lower[h] for h in TIME_HINTS if h in lower), df.columns[0])
    if not power_col:
        numeric = [c for c in df.columns
                   if c != time_col and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric:
            raise ValueError("No numeric column found. Pass power_col explicitly.")
        hit = next((c for c in numeric
                    if c.lower().strip() in ("w", "p")
                    or any(h in c.lower() for h in POWER_HINTS)), None)
        power_col = hit or numeric[0]
    return time_col, power_col


def load_series(src, freq="1h", time_col="", power_col="", max_rows=3000, scale=1.0, utc_offset=5.5,
                start_date="", end_date=""):
    """src: path or file-like CSV. start_date/end_date (YYYY-MM-DD) select a window; otherwise the last max_rows rows. Returns (series, info). `scale` converts units (e.g. 0.001 for W->kW)."""
    df = pd.read_csv(src, na_values=["NA", "NaN", ""])
    tcol, pcol = detect_columns(df, time_col, power_col)
    idx = _parse_time(df[tcol], utc_offset)
    s = pd.Series(pd.to_numeric(df[pcol], errors="coerce").values * scale, index=idx)
    s = s[s.index.notna()].dropna().sort_index()
    s = s[~s.index.duplicated()]
    s = s.resample(freq).mean().interpolate(limit=6).dropna()
    if start_date or end_date:
        s = s.loc[start_date or None: end_date or None]   # local dates, e.g. "2017-08-28"
    else:
        s = s.iloc[-max_rows:]
    if len(s) < 24 * 14:
        raise ValueError(f"Only {len(s)} rows after resampling to {freq}; need at least two weeks of data in the chosen window.")
    info = {"time_col": tcol, "power_col": pcol, "rows": int(len(s)), "freq": freq,
            "start": str(s.index[0]), "end": str(s.index[-1])}
    return s, info


def synthetic_series(days=70, seed=1, freq="1h"):
    """Campus-like demo load: busy weekday daytime, quiet nights and weekends."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-05", periods=days * 24, freq=freq)
    h, wk = idx.hour.values, idx.dayofweek.values >= 5
    day = ((h >= 8) & (h <= 18) & ~wk).astype(float)
    v = 6 + 38 * day * np.sin(np.clip((h - 7) / 12, 0, 1) * np.pi) + rng.normal(0, 1.2, len(idx))
    return pd.Series(np.maximum(v, 0.5), index=idx)
