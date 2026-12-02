from fastapi import FastAPI, UploadFile, File, Form, Request, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from pathlib import Path
from typing import Optional
import uvicorn, os
from pydantic import BaseModel

import model_service
import database
import utterance_buffer

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ─── Konfigurasi ────────────────────────────────────────────
SAVE_DIR = "audio_received"
os.makedirs(SAVE_DIR, exist_ok=True)

# ─── Skema request untuk endpoint siswa ──────────────────────
class StudentIn(BaseModel):
    name: str
    kelas: str
    nis: Optional[str] = None
    no_absen: Optional[int] = None
    device_id: Optional[str] = None
    parent_name: Optional[str] = None
    parent_phone: Optional[str] = None


class StudentUpdate(BaseModel):
    name: Optional[str] = None
    kelas: Optional[str] = None
    nis: Optional[str] = None
    no_absen: Optional[int] = None
    device_id: Optional[str] = None
    parent_name: Optional[str] = None
    parent_phone: Optional[str] = None

# ─── Counter sesi ────────────────────────────────────────────
stats = {
    "total_received": 0,
    "total_bytes": 0,
    "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}


@app.on_event("startup")
def startup_event():
    database.init_db()
    model_service.load_artifacts()

# ─── Upload endpoint ─────────────────────────────────────────
@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    data = await file.read()

    # Nama file: timestamp + nomor urut
    stats["total_received"] += 1
    seq = stats["total_received"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_seq{seq:04d}.wav"
    filepath = os.path.join(SAVE_DIR, filename)

    with open(filepath, "wb") as f:
        f.write(data)

    size_kb = len(data) / 1024
    stats["total_bytes"] += len(data)

    print(f"[{seq:04d}] SAVED  {filename}  ({size_kb:.1f} KB)  "
          f"| Total: {stats['total_received']} file  "
          f"({stats['total_bytes']/1024:.0f} KB)")

    return {
        "status": "ok",
        "file": filename,
        "seq": seq,
        "size_kb": round(size_kb, 1),
    }

# ─── Stats endpoint ──────────────────────────────────────────
@app.get("/stats")
def get_stats():
    files = os.listdir(SAVE_DIR)
    return {
        "status": "running",
        "started_at": stats["started_at"],
        "total_received": stats["total_received"],
        "total_size_mb": round(stats["total_bytes"] / (1024*1024), 2),
        "files_in_folder": len(files),
    }

# ─── Predict endpoint ────────────────────────────────────────
@app.post("/predict")
async def predict_endpoint(
    request: Request,
    file: UploadFile = File(...),
    device_id: Optional[str] = Form(default=None),
    utterance_id: Optional[str] = Form(default=None),
    seq: int = Form(default=1),
    is_last: bool = Form(default=True),
):
    data = await file.read()

    # .Device lama (firmware belum update) nggak kirim utterance_id -- treat sebagai
    # .utterance 1-chunk sendiri biar tetap kompatibel, nggak numpuk ke buffer siapa pun.
    uid = utterance_id or f"legacy_{device_id}_{datetime.now().timestamp()}"
    utterance_buffer.add_chunk(uid, seq, data, device_id)

    if not is_last:
        # .Masih ada potongan lanjutan yang ditunggu -- jangan transkripsi dulu,
        # .cuma buffer. Hemat compute (dulu tiap potongan ditranskripsi walau nanti
        # .dibuang) sekaligus nyegah transkrip ngaco dari fragmen yang nggak selaras
        # .batas kata (lihat context.md BullyingDetector, temuan tes v5.10).
        return {"status": "buffered", "utterance_id": uid, "seq": seq}

    combined_wav = utterance_buffer.finalize(uid)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = Path(file.filename or "audio.wav").name
    dev_tag = Path(device_id).name if device_id else "unknown"
    filename = f"{timestamp_str}_{dev_tag}_{safe_name}"
    filepath = os.path.join(SAVE_DIR, filename)

    with open(filepath, "wb") as f:
        f.write(combined_wav)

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
        client_ip=client_ip,
        device_id=device_id,
        filtered_reason=result["filtered_reason"]
    )

    return {
        "id": detection_id,
        "filename": filename,
        "label": result["label"],
        "confidence": result["confidence"],
        "transcript": result["transcript"],
        "no_speech_prob": result["no_speech_prob"],
        "avg_logprob": result["avg_logprob"],
        "compression_ratio": result["compression_ratio"],
        "filtered_reason": result["filtered_reason"],
        "device_id": device_id
    }

# ─── Audio playback endpoint ─────────────────────────────────
@app.get("/audio/{filename}")
def get_audio(filename: str):
    safe_name = Path(filename).name
    filepath = os.path.join(SAVE_DIR, safe_name)
    if not os.path.isfile(filepath):
        return JSONResponse(status_code=404, content={"error": "file not found"})
    return FileResponse(filepath, media_type="audio/wav")

# ─── History endpoint ────────────────────────────────────────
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

# ─── Detection stats endpoint ────────────────────────────────
@app.get("/detection-stats")
def detection_stats_endpoint(
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
):
    return database.get_stats(start_date=start_date, end_date=end_date)

# ─── Root ────────────────────────────────────────────────────
# ─── Students CRUD ───────────────────────────────────────────
# Relasi ke tabel `detections` yang sudah ada dilakukan lewat pencocokan
# device_id (lihat database.py). Endpoint ini dipakai aplikasi mobile untuk
# fitur "Murid".

@app.post("/students")
def create_student(payload: StudentIn):
    try:
        new_id = database.insert_student(
            name=payload.name,
            kelas=payload.kelas,
            nis=payload.nis,
            no_absen=payload.no_absen,
            device_id=payload.device_id,
            parent_name=payload.parent_name,
            parent_phone=payload.parent_phone,
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return database.get_student(new_id)


@app.get("/students")
def list_students():
    results = database.get_students()
    return {"count": len(results), "results": results}


@app.get("/students/{student_id}")
def get_student(student_id: int):
    student = database.get_student(student_id)
    if student is None:
        raise HTTPException(status_code=404, detail="Siswa tidak ditemukan")
    return student


@app.put("/students/{student_id}")
def edit_student(student_id: int, payload: StudentUpdate):
    try:
        updated = database.update_student(
            student_id,
            name=payload.name,
            kelas=payload.kelas,
            nis=payload.nis,
            no_absen=payload.no_absen,
            device_id=payload.device_id,
            parent_name=payload.parent_name,
            parent_phone=payload.parent_phone,
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if updated is None:
        raise HTTPException(status_code=404, detail="Siswa tidak ditemukan")
    return database.get_student(student_id)


@app.delete("/students/{student_id}")
def remove_student(student_id: int):
    deleted = database.delete_student(student_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Siswa tidak ditemukan")
    return {"status": "deleted", "id": student_id}


@app.get("/students/{student_id}/detections")
def student_detections(student_id: int, limit: int = Query(default=100, le=500)):
    """Daftar deteksi milik SATU siswa saja (direlasikan lewat device_id).
    Dipakai halaman Laporan: Murid diklik -> hanya deteksi milik dia."""
    student, results = database.get_detections_for_student(student_id, limit=limit)
    if student is None:
        raise HTTPException(status_code=404, detail="Siswa tidak ditemukan")
    return {"student": student, "count": len(results), "results": results}


# ─── Root ────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "running",
        "endpoints": [
            "/upload", "/stats", "/predict", "/history", "/detection-stats",
            "/students", "/students/{id}", "/students/{id}/detections"
        ]
    }

# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Bullying Detector — Server Penerima Audio")
    print(f"  Menyimpan ke: {os.path.abspath(SAVE_DIR)}")
    print(f"  Dimulai: {stats['started_at']}")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)
