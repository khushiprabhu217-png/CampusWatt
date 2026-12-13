Quantum Kernel-Based Anomaly Detection for Smart Electricity Consumption Monitoring in Campus Buildings - Phase I
Khushi Prabhu (1BM25MC043) | Guide: [GUIDE NAME]
Department of Computer Applications, BMS College of Engineering   [check department/guide before submitting]

Files
  Quantum_Kernel_Campus_Energy_Anomaly.ipynb   Notebook (code + outputs of the run reported in the PDF)
  Report_Quantum_Kernel_Campus_Energy_Anomaly.pdf   Phase I report
  data/acad_build....csv                       Dataset (I-BLEND Academic building main meter, IIIT-Delhi)
  make_hourly_csv.py                           Optional: makes a small hourly version of the dataset
  code/campuswatt/                             Web dashboard + Python backend (FastAPI), same pipeline as the notebook
  requirements.txt                             Python packages

How to run the notebook (VS Code)
  1. Open this folder in VS Code. Create the environment once:
       python -m venv .venv
       .venv\Scripts\activate            (Mac/Linux: source .venv/bin/activate)
       pip install -r requirements.txt
  2. Open the .ipynb, click "Select Kernel" (top right), choose the .venv Python.
  3. Check the dataset is in the data folder, then click "Run All". A full run takes about 5-10 minutes on a CPU.
  Google Colab also works: upload the notebook and energy_dataset.zip (see the first cells).

How to run the dashboard (optional)
  cd code\campuswatt
  python -m uvicorn main:app --reload        then open http://localhost:8000
  Data tab: drop in the CSV, set the dates, press "Run all models".

Phase I scope
  One building (Academic block, hourly kW, Asia/Kolkata time). Models: Quantum-kernel One-Class SVM (exact
  statevector simulation of a 4-qubit ZZ-style feature map in numpy, no quantum hardware), RBF One-Class SVM and
  Isolation Forest. No anomaly labels exist in I-BLEND, so labelled anomalies are injected into the later part of the
  data for evaluation. Time split: 50% train / 20% validation / 30% test; settings and the alarm threshold are chosen
  on validation data only. Results are mean +/- std over 10 seeds with Wilcoxon signed-rank tests. Extra
  experiments: semester-break drift, feature ablation, qubit count, shot noise.
