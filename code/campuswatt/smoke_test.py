"""Quick check without the web server: python smoke_test.py [optional.csv]"""
import sys, json
from data import load_series, synthetic_series
from pipeline import run

s = load_series(sys.argv[1], scale=0.001)[0] if len(sys.argv) > 1 else synthetic_series()
res = run(s, repeats=6)
for m in res["models"].values():
    print(f"{m['name']:32s}", json.dumps(m["metrics"]), "chosen:", m["params"])
for t in res["tests"]:
    print(t)
