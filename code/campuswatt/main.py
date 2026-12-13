"""CampusWatt API. Run:  uvicorn main:app --reload   then open http://localhost:8000"""
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from data import load_series, synthetic_series
from pipeline import run

app = FastAPI(title="CampusWatt")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/analyse")
def analyse(file: Optional[UploadFile] = File(None), n_qubits: int = Form(4), nu: float = Form(0.05),
            freq: str = Form("1h"), shots: int = Form(0), time_col: str = Form(""),
            power_col: str = Form(""), max_rows: int = Form(3000), scale: float = Form(1.0),
            bandwidth: float = Form(0.5), utc_offset: float = Form(5.5),
            start_date: str = Form(""), end_date: str = Form(""), repeats: int = Form(10),
            alpha: float = Form(0.05)):
    """No file -> synthetic demo series. n_qubits is capped at 8 to keep simulation fast."""
    try:
        if file is None:
            s, info = synthetic_series(), {"source": "synthetic demo"}
        else:
            s, info = load_series(file.file, freq, time_col, power_col, max_rows, scale, utc_offset,
                                 start_date, end_date)
        out = run(s, n_qubits=max(2, min(n_qubits, 8)), nu=nu, shots=shots, alpha=alpha,
                  repeats=max(6, min(repeats, 30)))
        out["info"] = info
        return out
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
