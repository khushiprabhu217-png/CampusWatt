"""Make a SMALL hourly file from the raw I-BLEND Academic building CSV (optional, saves upload size).

Usage (from this folder, with the .venv active):
    python make_hourly_csv.py "D:\\path\\to\\acad_build_mains.csv" data\\acad_build_hourly_kW.csv

Steps: read timestamp and power, convert UNIX time to Asia/Kolkata (+5:30), watts to kW, average each hour.
The notebook accepts this file in place of the raw one."""
import sys
import pandas as pd

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else "acad_build_hourly_kW.csv"
head = pd.read_csv(src, nrows=5)
tcol = next((c for c in head.columns if c.lower().strip() in ("timestamp", "time", "datetime")), head.columns[0])
pcol = next((c for c in head.columns if c.lower().strip() in ("power", "w", "kw")), None)
if pcol is None:
    sys.exit(f"No power column found in {list(head.columns)}")
df = pd.read_csv(src, usecols=[tcol, pcol], na_values=["NA", "NaN", ""])
ts = pd.to_numeric(df[tcol], errors="coerce")
unit = "ms" if ts.median() > 1e11 else "s"
idx = pd.to_datetime(ts, unit=unit, errors="coerce") + pd.Timedelta(hours=5.5)
s = pd.Series(pd.to_numeric(df[pcol], errors="coerce").values / 1000.0, index=idx)
s = s[s.index.notna()].dropna().sort_index()
s = s[~s.index.duplicated()].resample("1h").mean().dropna().round(3)
s.rename("power_kW").rename_axis("timestamp_local").to_csv(dst)
print(f"Wrote {dst}: {len(s):,} hourly rows, {s.index[0]} to {s.index[-1]}")
