"""
Ini CONTOH integrasi, bukan pengganti main.py kamu.
Salin bagian-bagian relevan ke main.py yang sudah ada (yang punya endpoint /, /upload, /stats).
"""

from fastapi import FastAPI, UploadFile, File, Request, Query
from fastapi.responses import JSONResponse
from typing import Optional
import os
import shutil
from datetime import datetime

import model_service
import database

app = FastAPI()

UPLOAD_DIR = "audio_received"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.on_event("startup")
def startup_event():
    database.init_db()
    model_service.load_artifacts()


@app.post("/predict")
async def predict_endpoint(request: Request, file: UploadFile = File(...)):
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp_str}_{file.filename}"
    filepath = os.path.join(UPLOAD_DIR, filename)

    with open(filepath, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = model_service.predict(filepath)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    client_ip = request.client.host if request.client else None

    detection_id = database.insert_detection(
        filename=filename,
        transcript=result["transcript"],
        predicted_label=result["label"],
        confidence=result["confidence"],
        client_ip=client_ip
    )

    return {
        "id": detection_id,
        "filename": filename,
        "label": result["label"],
        "confidence": result["confidence"],
        "transcript": result["transcript"]
    }


@app.get("/history")
def history_endpoint(
    label: Optional[str] = Query(default=None),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    min_confidence: Optional[float] = Query(default=None),
    limit: int = Query(default=100, le=500)
):
    results = database.get_history(
        label=label,
        start_date=start_date,
        end_date=end_date,
        min_confidence=min_confidence,
        limit=limit
    )
    return {"count": len(results), "results": results}


@app.get("/detection-stats")
def detection_stats_endpoint():
    return database.get_stats()
