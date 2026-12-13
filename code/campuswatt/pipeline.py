"""Split (train / validation / test) -> inject labelled anomalies -> tune on validation -> test -> repeat over seeds."""
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from features import build_features
from models import IForest, QuantumOCSVM, RBFOCSVM

GRIDS = {  # hyper-parameters are chosen on the validation slice only, never on test rows
    "qk": [{"bandwidth": b} for b in (0.25, 0.5, 1.0)],
    "rbf": [{"gamma_mult": g} for g in (0.25, 1.0, 4.0)],
    "iforest": [{}],
}
NAMES = {"qk": "Quantum kernel", "rbf": "RBF", "iforest": "Isolation Forest"}
METRICS = ["precision", "recall", "f1", "pr_auc", "roc_auc", "false_alarm_rate", "runtime_s"]


def inject_anomalies(s: pd.Series, start: int, rate=0.04, seed=0):
    """Add labelled synthetic anomalies to rows >= start. Returns (new series, 0/1 labels)."""
    rng = np.random.default_rng(seed)
    v, n = s.values.copy(), len(s)
    y = np.zeros(n, dtype=int)
    p90 = np.percentile(v[:start], 90)
    night = np.where((s.index.hour < 6) | (s.index.dayofweek >= 5))[0]
    night = night[night >= start]
    for _ in range(max(3, int((n - start) * rate / 2.5))):
        kind = rng.choice(["spike", "offhours", "drop"])
        pool = night if (kind == "offhours" and len(night)) else np.arange(start, n - 5)
        st, L = int(rng.choice(pool)), int(rng.integers(1, 5))
        sl = slice(st, min(st + L, n))
        if kind == "spike":
            v[sl] = v[sl] * rng.uniform(1.6, 2.2) + 0.1 * p90
        elif kind == "offhours":
            v[sl] = v[sl] + rng.uniform(0.5, 0.9) * p90
        else:
            v[sl] = v[sl] * rng.uniform(0.1, 0.4)
        y[sl] = 1
    return pd.Series(v, index=s.index), y


def _metrics(y, scores, flags, seconds):
    out = {"runtime_s": round(seconds, 2)}
    if y.sum() == 0 or y.sum() == len(y):
        return out
    out.update(
        precision=precision_score(y, flags, zero_division=0),
        recall=recall_score(y, flags, zero_division=0),
        f1=f1_score(y, flags, zero_division=0),
        pr_auc=average_precision_score(y, scores),
        roc_auc=roc_auc_score(y, scores),
        false_alarm_rate=float(((flags == 1) & (y == 0)).sum() / (y == 0).sum()),
    )
    return out


def _make(key, n_q, nu, shots, seed, params):
    if key == "qk":
        return QuantumOCSVM(n_q, nu, shots=shots, seed=seed, **params)
    if key == "rbf":
        return RBFOCSVM(n_q, nu, **params)
    return IForest(n_q, nu, seed=seed)


def single_run(s, seed, n_qubits, nu, shots, alpha, max_train, tr_frac=0.5, val_frac=0.2):
    n = len(s)
    c1, c2 = int(n * tr_frac), int(n * (tr_frac + val_frac))
    s2, y = inject_anomalies(s, c1, seed=seed)
    Xc = build_features(s, c1)[0].values                      # clean features (for the alarm threshold)
    Xi, exp, sd = build_features(s2, c1)                      # features with injected anomalies
    Xi = Xi.values
    rng = np.random.default_rng(seed)
    tr = np.sort(rng.choice(c1, size=min(max_train, c1), replace=False))
    out = {}
    for key, grid in GRIDS.items():
        t0, best = time.perf_counter(), None
        for p in grid:
            det = _make(key, n_qubits, nu, shots, seed, p).fit(Xc[tr])
            pr = (average_precision_score(y[c1:c2], det.score(Xi[c1:c2]))
                  if len(grid) > 1 and y[c1:c2].any() else 0.0)
            if best is None or pr > best[0]:
                best = (pr, p, det)
        _, p, det = best
        thr = np.quantile(det.score(Xc[c1:c2]), 1 - alpha)    # alarm when score exceeds the (1-alpha) level seen on clean validation rows
        scores = det.score(Xi)
        flags = (scores > thr).astype(int)
        out[key] = {"name": det.name, "params": p, "flags": flags,
                    "metrics": _metrics(y[c2:], scores[c2:], flags[c2:], time.perf_counter() - t0)}
    return out, s2, y, exp, sd


def run(s: pd.Series, n_qubits=4, nu=0.05, shots=0, alpha=0.05, repeats=10, max_train=600, seed=0):
    runs = [single_run(s, seed + r, n_qubits, nu, shots, alpha, max_train) for r in range(repeats)]
    first, s2, y, exp, sd = runs[0]
    models, vals = {}, {}
    for key in GRIDS:
        mean, std = {}, {}
        for m in METRICS:
            v = [r[0][key]["metrics"][m] for r in runs if m in r[0][key]["metrics"]]
            vals[(key, m)] = v
            if v:
                mean[m], std[m] = round(float(np.mean(v)), 3), round(float(np.std(v)), 3)
        models[key] = {"name": first[key]["name"], "flags": first[key]["flags"].tolist(),
                       "metrics": mean, "std": std, "params": first[key]["params"]}
    tests = []
    for a, b in (("qk", "rbf"), ("qk", "iforest")):
        for m in ("pr_auc", "f1"):
            x, z = np.array(vals[(a, m)]), np.array(vals[(b, m)])
            if len(x) != len(z) or len(x) < 6:
                continue
            try:
                p = 1.0 if np.allclose(x, z) else float(wilcoxon(x, z).pvalue)
            except ValueError:
                p = None
            tests.append({"pair": f"{NAMES[a]} vs {NAMES[b]}", "metric": m,
                          "mean_diff": float(np.mean(x - z)), "p": p})
    points = [{"t": t.isoformat(), "v": round(float(v), 3), "exp": round(float(e), 3),
               "sd": round(float(d), 3), "y": int(l)}
              for t, v, e, d, l in zip(s2.index, s2.values, exp, sd, y)]
    return {"points": points, "models": models, "tests": tests,
            "params": {"n_qubits": n_qubits, "nu": nu, "shots": shots, "alpha": alpha, "repeats": repeats,
                       "split": "50% train / 20% validation / 30% test"}}
