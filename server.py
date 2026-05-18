from fastapi import FastAPI, UploadFile, File
from datetime import datetime
import uvicorn, os

app = FastAPI()

# ─── Konfigurasi ────────────────────────────────────────────
SAVE_DIR = "audio_received"
os.makedirs(SAVE_DIR, exist_ok=True)

# ─── Counter sesi ────────────────────────────────────────────
stats = {
    "total_received": 0,
    "total_bytes": 0,
    "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}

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

# ─── Root ────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "running", "endpoints": ["/upload", "/stats"]}

# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Bullying Detector — Server Penerima Audio")
    print(f"  Menyimpan ke: {os.path.abspath(SAVE_DIR)}")
    print(f"  Dimulai: {stats['started_at']}")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)