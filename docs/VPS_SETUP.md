# Dokumentasi VPS — Bullying Detector Server

Status: server production sudah jalan dan diverifikasi (26 Juli 2026).

## 1. Info VPS

| Item | Detail |
|---|---|
| Provider | Jagoan Hosting |
| OS | Ubuntu 20.04.6 LTS (Focal Fossa) |
| Spek | 4 vCPU, 4 GB RAM |
| Akses | SSH, atau console berbasis browser dari panel Jagoan Hosting (bisa login `root` langsung, berguna kalau SSH ke-lock oleh firewall) |
| User yang dipakai | `root` (tidak ada user non-root terpisah — cukup untuk skala project skripsi, tapi berarti semua service jalan dengan privilege root) |
| Lokasi project | `/opt/bullying-server` |
| Repo | `https://github.com/nasyihulwan/bullying-server` |

### Cara masuk

```bash
ssh root@<IP_VPS>
```

Kalau SSH gagal/ke-lock (misal salah setting firewall), pakai console dari dashboard Jagoan Hosting — itu akses langsung ke server (setara colok monitor+keyboard), tidak lewat jaringan jadi tidak kena aturan firewall.

## 2. Software yang ter-install

| Software | Versi | Cara install | Lokasi binary |
|---|---|---|---|
| Python | 3.11.9 | **Compile dari source** (`./configure && make altinstall`) — bukan dari apt/PPA | `/usr/local/bin/python3.11` |
| Python (bawaan sistem) | 3.8.10 | Bawaan Ubuntu 20.04 | `/usr/bin/python3` — **jangan dipakai untuk project ini** (lihat bagian "Jangan dilakukan") |
| Node.js | 20.20.2 | NodeSource setup script (`setup_20.x`) | `/usr/bin/node` |
| ffmpeg | dari apt (`apt install ffmpeg`) | apt | dibutuhkan oleh `openai-whisper` untuk decode audio |
| nginx | 1.18.0 (apt) | apt | serve dashboard React (static build) |
| git | 2.25.1 | bawaan sistem | — |

**Kenapa Python di-compile dari source:** PPA `deadsnakes` (sumber umum untuk Python versi baru di Ubuntu) sudah tidak menerbitkan paket untuk Ubuntu 20.04/focal (repo `InRelease` masih bisa di-fetch tapi index paketnya kosong). Karena itu Python 3.11 di-compile manual. Kalau di masa depan perlu install ulang/update Python, ulangi proses compile ini — **jangan** coba `apt install python3.11` lagi kecuali sudah dicek ulang PPA-nya aktif.

### Python virtual environment

```
/opt/bullying-server/venv/
```

Dibuat dengan `python3.11 -m venv venv`. Semua dependency Python ada di sini, terisolasi dari `python3` sistem (3.8).

Dependency utama (lihat `requirements.txt` di repo):
- `fastapi`, `uvicorn[standard]`, `python-multipart` — web server
- `librosa`, `soundfile`, `numpy` — ekstraksi fitur audio (MFCC)
- `joblib`, `scikit-learn==1.9.0` — load & jalankan model K-NN
- `openai-whisper` — transkripsi audio ke teks (butuh `ffmpeg`)

**Catatan versi scikit-learn:** model artifacts (`model_artifacts/*.joblib`) di-pickle dengan scikit-learn 1.6.1, sedangkan environment jalan di 1.9.0. Ini keputusan sadar yang sudah diambil sebelumnya (bukan bug) — muncul warning `InconsistentVersionWarning` di log tapi hasil prediksi masih dianggap valid. Jangan "perbaiki" dengan downgrade sklearn tanpa evaluasi ulang akurasi model.

## 3. Struktur direktori project

```
/opt/bullying-server/
├── server.py              # entrypoint FastAPI (dijalankan via systemd, bukan langsung)
├── model_service.py        # load model + inference (MFCC, whisper, K-NN)
├── database.py             # akses SQLite
├── requirements.txt
├── model_artifacts/         # file .joblib model (ikut ke-clone dari git)
├── venv/                    # Python 3.11 virtualenv (tidak di git)
├── dashboard/               # source dashboard React
│   └── dist/                # hasil `npm run build`, yang di-serve nginx
├── audio_received/          # file audio yang diupload (auto-dibuat, tidak di git)
├── bullying_detection.db    # SQLite, auto-dibuat saat server start (tidak di git)
└── deploy/
    ├── bullying-server.service   # unit file systemd (sudah dipasang ke /etc/systemd/system/)
    └── nginx.conf                 # config nginx (sudah dipasang ke /etc/nginx/sites-available/)
```

## 4. Service yang berjalan

### `bullying-server` (systemd) — backend FastAPI, port 8000

```bash
systemctl status bullying-server     # cek status
systemctl restart bullying-server    # restart (misal setelah update kode/model)
journalctl -u bullying-server -f     # lihat log real-time
journalctl -u bullying-server -n 100 --no-pager   # 100 baris log terakhir
```

Konfigurasi ada di `/etc/systemd/system/bullying-server.service` (sumber: `deploy/bullying-server.service` di repo). Jalan sebagai `root`, `Restart=on-failure` jadi auto-restart kalau crash.

Model whisper "base" (~140MB) ter-cache di `~/.cache/whisper` (home root, karena service jalan sebagai root) — sudah terdownload, tidak perlu download ulang kecuali cache dihapus.

### `nginx` — reverse proxy/static server, port 80

```bash
nginx -t                     # WAJIB dicek sebelum reload, test syntax config
systemctl reload nginx       # apply config baru tanpa downtime
systemctl status nginx
```

Config: `/etc/nginx/sites-available/bullying-server` (symlink ke `sites-enabled/`), serve isi `dashboard/dist/`.

### Update kode (redeploy)

```bash
cd /opt/bullying-server
git pull
venv/bin/pip install -r requirements.txt   # kalau ada dependency baru
systemctl restart bullying-server

# kalau ada perubahan di dashboard/:
cd dashboard && npm install && npm run build
cd .. && nginx -t && systemctl reload nginx
```

## 5. Firewall (ufw)

Aktif, dengan rule:
- `OpenSSH` (port 22) — **wajib ada, jangan sampai hilang** atau akses SSH akan terputus permanen (harus recovery lewat console provider)
- `80` — dashboard (nginx)
- `8000` — backend API (dashboard & mobile app akses langsung ke port ini)

Cek rule aktif: `ufw status`

## 6. Yang TIDAK boleh dilakukan di VPS ini

1. **Jangan install/aktifkan Apache2 lagi.** VPS ini datang dengan Apache2 pre-installed (kemungkinan bawaan image default Jagoan Hosting) yang bentrok di port 80 dengan nginx. Sudah di-`stop` + `disable`. Kalau ada proses lain nanti minta port 80, cek dulu `ss -tlnp | grep :80` sebelum ambil tindakan.
2. **Jangan pakai `python3`/`pip3` polos untuk apapun yang berhubungan dengan project ini** — itu Python 3.8 sistem, tidak kompatibel dengan `scikit-learn==1.9.0`/`openai-whisper` yang dipakai. Selalu pakai `venv/bin/python` / `venv/bin/pip`, atau `python3.11` kalau di luar venv.
3. **Jangan `make install` saat compile Python dari source** (kalau perlu reinstall/update versi) — selalu `make altinstall`. `make install` akan menimpa `/usr/bin/python3` sistem yang dipakai `apt` dan tool sistem lain, berisiko merusak OS.
4. **Jangan uninstall/matikan `ffmpeg`.** Tanpa ini, `/predict` akan gagal total saat whisper coba decode audio (error mirip "ffmpeg not found").
5. **Jangan `ufw disable` atau hapus rule `OpenSSH`** tanpa punya akses console provider yang sudah dites bisa dipakai — risiko kekunci total dari server.
6. **Jangan `systemctl reload/restart nginx` tanpa `nginx -t` dulu.** Config yang salah syntax akan bikin nginx gagal reload/start.
7. **Jangan hapus folder `venv/`** kecuali siap install ulang semua dependency dari nol (termasuk `torch` yang dibawa `openai-whisper`, ini berat & makan waktu).
8. **CORS backend saat ini `allow_origins=["*"]`** (semua origin diizinkan) — sengaja dibuat terbuka untuk memudahkan development dashboard & mobile app. Ini oke untuk skala skripsi, tapi **jangan dianggap aman untuk production sungguhan** tanpa autentikasi tambahan kalau nanti dipakai lebih serius.
9. **Tidak ada autentikasi/API key di endpoint manapun saat ini** — siapa saja yang tahu IP VPS bisa akses `/predict`, `/history`, dll. Jangan taruh data sensitif asli (nama murid, dll) tanpa mempertimbangkan ini dulu.
10. **SQLite (`bullying_detection.db`) bukan untuk concurrent write tinggi.** Kalau nanti banyak device/mobile app kirim data bersamaan dalam volume besar, ini bisa jadi bottleneck — belum ada rencana migrasi ke database lain saat ini.
