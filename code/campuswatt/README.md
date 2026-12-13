# CampusWatt: quantum kernel anomaly detection for campus electricity

## Run
    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python smoke_test.py                                    # checks the models, no server needed
    uvicorn main:app --reload                               # then open http://localhost:8000

Open the Data tab, optionally drop in a CSV (timestamp column + power column), and press **Run all models**.
With no file it uses a synthetic series.

## Files
- data.py: CSV loader with column auto-detection, resampling, synthetic demo series
- features.py: time, rolling and "usual load for this hour of the week" features (profile from training rows only)
- models.py: numpy statevector quantum kernel + One-Class SVM, RBF One-Class SVM, Isolation Forest
- pipeline.py: chronological split, labelled anomaly injection on test rows, metrics
- main.py: FastAPI app (also serves static/index.html)
- qiskit_kernel.py: optional Qiskit cross-check of the kernel (untested)

## Using the real I-BLEND files
1. Unzip, open one Academic-building file and note the timestamp and power column names.
2. If auto-detection picks the wrong column, pass `time_col` / `power_col` (add inputs to the UI or edit the Form defaults in main.py).
3. If power is in watts and you want kW, send `scale=0.001`.
4. Start with `freq=1h` and `max_rows=3000` (about 4 months). Larger files make the kernel matrix slow.

## Honest caveats
- Metrics come from injected synthetic anomalies, not real labelled faults. Say so in the paper, or add proxy labels from the occupancy/calendar data.
- Rolling features spread an anomaly into the next few rows, which counts as extra false alarms. Report this or use shorter windows.
- Kernel width (the angle range) changes the quantum result a lot. Choose it on a validation slice of the training period, never on the test rows.
- The kernel is simulated exactly. The `shots` option only adds sampling noise; it is not a hardware noise model.

## Version 2 changes
- Date window: pick From / To on the Data tab (local dates). Use a window inside one semester for the main experiment.
- 50% train / 20% validation / 30% test (in time order). Kernel width and RBF gamma are picked on the validation slice.
- The alarm threshold is the (1 - alarm rate) quantile of scores on clean validation rows, so false alarms are controlled instead of inherited from the SVM.
- 10 or 20 repeats with different seeds (injected anomalies and training subsample change). Table shows mean +/- std; Wilcoxon signed-rank tests compare quantum vs RBF and vs Isolation Forest. The test needs at least 6 repeats.
- check_time.py: run it on the raw CSV to confirm the time shift.
