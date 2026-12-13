"""Find the right time shift for your CSV.   Usage:  python check_time.py path\\to\\acad_build_main.csv
Prints the average load for each hour of the day (UTC) and suggests the utc_offset that puts
the busy period at about 09:00-18:00 local time."""
import sys
import numpy as np
from data import load_series

if len(sys.argv) < 2:
    sys.exit("Give the CSV path, e.g. python check_time.py acad_build_main.csv")
s, info = load_series(sys.argv[1], freq="1h", max_rows=10**9, scale=0.001, utc_offset=0)
prof = s.groupby(s.index.hour).mean()
print(f"{info['rows']} hourly rows, {info['start']} to {info['end']}  (hours below are raw UTC)\n")
top = prof.max()
for h, v in prof.items():
    print(f"{h:02d}:00  {v:6.1f} kW  " + "#" * int(40 * v / top))
vals = prof.reindex(range(24)).values
sums = [sum(vals[(h + k) % 24] for k in range(9)) for h in range(24)]
start = int(np.argmax(sums))
center = start + 4.5                     # busy window = 9 hours
off = round(((13.5 - center + 12) % 24 - 12) * 2) / 2
print(f"\nBusiest 9-hour block in raw time starts at {start:02d}:00.")
print(f"Suggested utc_offset = {off:+.1f} hours  (puts that block at roughly 09:00-18:00 local).")
print("Type this number into the 'Time shift (h)' box on the Data tab before running.")
