# Dokumentasi API — Bullying Detector Server

Untuk keperluan integrasi aplikasi mobile.

## Base URL

```
http://<IP_VPS>:8000
```

Backend diakses **langsung di port 8000** (bukan lewat nginx port 80 — port 80 itu khusus serve dashboard web). Belum ada domain/HTTPS, jadi base URL-nya IP polos + port.

## Autentikasi

**Tidak ada.** Semua endpoint terbuka publik, tidak butuh API key/token. CORS diset `allow_origins=["*"]` jadi bisa diakses dari platform manapun (web, mobile, dll) tanpa restriksi origin.

## Format umum

- Semua endpoint mengembalikan **JSON**.
- Endpoint yang terima file pakai `multipart/form-data`.
- Tidak ada versioning di path (`/predict`, bukan `/v1/predict`).

---

## `POST /predict`

**Endpoint utama** — kirim rekaman audio, dapat hasil klasifikasi bullying + transkrip. Ini yang paling relevan untuk mobile app.

### Request

`Content-Type: multipart/form-data`

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `file` | file | Ya | Audio (wav/webm/ogg/m4a — apapun yang bisa didecode ffmpeg). Idealnya WAV 16kHz mono untuk hasil konsisten dengan data training, tapi format lain otomatis di-convert lewat ffmpeg. |
| `device_id` | string | Tidak | Identifier pengirim (misal ID device M5Stick, atau bisa dipakai user/device ID dari mobile app). Kalau tidak dikirim, tersimpan `null` di history. |

### Response `200 OK`

```json
{
  "id": 55,
  "filename": "20260726_143012_rekaman.wav",
  "label": "Ejekan",
  "confidence": 0.87,
  "transcript": "kamu memang gendut sekali",
  "device_id": "mobile_app_001"
}
```

| Field | Tipe | Keterangan |
|---|---|---|
| `id` | int | ID baris di database (dipakai untuk referensi ke `/history`) |
| `filename` | string | Nama file audio yang disimpan di server |
| `label` | string | Salah satu dari 5 kelas — lihat [Daftar Label](#daftar-label) |
| `confidence` | float \| null | 0.0–1.0, confidence dari model K-NN. Bisa `null` kalau model tidak mendukung `predict_proba` |
| `transcript` | string | Hasil transkripsi Whisper (bisa string kosong `""` kalau audio tidak ada suara/tidak terdengar) |
| `device_id` | string \| null | Sama seperti yang dikirim di request |

### Response `500 Internal Server Error`

```json
{ "error": "pesan error dari exception" }
```

Terjadi kalau proses ekstraksi fitur/prediksi gagal (misal file audio corrupt, atau format yang benar-benar tidak didukung ffmpeg).

### Contoh (curl)

```bash
curl -X POST http://<IP_VPS>:8000/predict \
  -F "file=@rekaman.wav" \
  -F "device_id=mobile_app_001"
```

### Catatan integrasi mobile

- Setiap panggilan `/predict` otomatis **tersimpan ke database** (row baru di tabel `detections`) — tidak ada mode "dry-run"/preview tanpa simpan.
- Tidak ada limit ukuran file eksplisit di endpoint (perhatikan timeout di sisi client untuk audio panjang, karena whisper transcribe di CPU VPS ini butuh beberapa detik per request).
- IP pengirim (`client_ip`) otomatis tercatat di server dari request, tidak perlu dikirim manual.

---

## `GET /history`

Ambil riwayat deteksi, dengan filter opsional. Dipakai dashboard untuk tabel riwayat — bisa dipakai mobile app untuk halaman histori juga.

### Query params (semua opsional)

| Param | Tipe | Keterangan |
|---|---|---|
| `label` | string | Filter exact match (`Normal`, `Ejekan`, `Ancaman`, `Makian`, `Pengucilan`) |
| `start_date` | string | Filter `timestamp >= start_date` (format ISO, string comparison — lihat catatan format timestamp di bawah) |
| `end_date` | string | Filter `timestamp <= end_date` |
| `min_confidence` | float | Filter `confidence >= min_confidence` |
| `limit` | int | Default `100`, maksimum `500` |

### Response `200 OK`

```json
{
  "count": 2,
  "results": [
    {
      "id": 55,
      "timestamp": "2026-07-26T14:30:12.123456",
      "filename": "20260726_143012_rekaman.wav",
      "transcript": "kamu memang gendut sekali",
      "predicted_label": "Ejekan",
      "confidence": 0.87,
      "client_ip": "36.85.xx.xx",
      "device_id": "mobile_app_001"
    }
  ]
}
```

Urutan hasil: `timestamp DESC` (terbaru duluan).

### Contoh (curl)

```bash
curl "http://<IP_VPS>:8000/history?label=Ancaman&limit=20"
```

### Catatan format timestamp

`timestamp` disimpan sebagai `datetime.now().isoformat()` dari Python (contoh: `2026-07-26T14:30:12.123456`), **bukan UTC** — mengikuti timezone server VPS. Kalau `start_date`/`end_date` dipakai untuk filter, formatnya harus sama (string comparison langsung di SQL, bukan parsing tanggal cerdas).

---

## `GET /detection-stats`

Ringkasan statistik deteksi (total + breakdown per label). Dipakai untuk tile/dashboard summary.

### Response `200 OK`

```json
{
  "total_detections": 55,
  "per_label": {
    "Normal": 25,
    "Ejekan": 15,
    "Ancaman": 8,
    "Makian": 4,
    "Pengucilan": 3
  }
}
```

`per_label` hanya berisi label yang sudah pernah muncul minimal 1 kali (bukan selalu 5 key lengkap).

---

## `GET /`

Health check / root. Cek apakah server hidup.

### Response `200 OK`

```json
{
  "status": "running",
  "endpoints": ["/upload", "/stats", "/predict", "/history", "/detection-stats"]
}
```

---

## `POST /upload`

Endpoint lama, dipakai firmware M5StickC untuk kirim audio mentah **tanpa prediksi** — cuma disimpan ke disk. **Kemungkinan besar tidak relevan untuk mobile app** (pakai `/predict` kalau butuh hasil klasifikasi), didokumentasikan di sini untuk kelengkapan.

### Request

`multipart/form-data`, field `file` (wajib) — WAV PCM 16kHz 16-bit mono.

### Response `200 OK`

```json
{ "status": "ok", "file": "20260726_143012_seq0001.wav", "seq": 1, "size_kb": 42.3 }
```

Tidak insert ke database, tidak menjalankan model. Murni simpan file.

---

## `GET /stats`

Statistik sesi untuk endpoint `/upload` di atas (bukan statistik deteksi model — untuk itu pakai `/detection-stats`). Kemungkinan besar juga tidak relevan untuk mobile app.

### Response `200 OK`

```json
{
  "status": "running",
  "started_at": "2026-07-26 12:35:14",
  "total_received": 3,
  "total_size_mb": 0.12,
  "files_in_folder": 3
}
```

`total_received`/`total_size_mb` ke-reset tiap kali server restart (in-memory counter, bukan dari database).

---

## Daftar Label

Model mengklasifikasikan audio ke salah satu dari 5 kelas berikut:

| Label | Arti |
|---|---|
| `Normal` | Bukan bullying |
| `Ejekan` | Verbal bullying jenis ejekan/hinaan |
| `Ancaman` | Verbal bullying jenis ancaman |
| `Makian` | Verbal bullying jenis makian/umpatan |
| `Pengucilan` | Verbal bullying jenis pengucilan/eksklusi sosial |

Nilai `label`/`predicted_label` di response API selalu salah satu string persis di atas (case-sensitive).

## Ringkasan endpoint mana yang dipakai mobile app

Untuk kebutuhan aplikasi mobile, endpoint yang relevan:
- **`POST /predict`** — kirim rekaman, dapat hasil klasifikasi (fungsi utama)
- **`GET /history`** — tampilkan riwayat deteksi
- **`GET /detection-stats`** — tampilkan ringkasan/statistik

`/upload` dan `/stats` adalah endpoint legacy untuk firmware M5StickC, tidak perlu dipakai mobile app.
