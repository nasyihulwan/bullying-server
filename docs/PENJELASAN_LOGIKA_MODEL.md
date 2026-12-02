# Penjelasan Logika Model Deteksi Verbal Bullying: dari Dataset sampai Prediksi

> Bahan untuk menyusun PPT penjelasan ke dosen. Semua klaim di bawah dicek langsung ke kode (laptop + VPS production), ke artifact model, dan ke dokumen hasil training di Drive. Per tanggal **26 Oktober 2026**.
>
> **Sumber yang dipakai:**
> - Repo `C:\Code\bullying-server\` (lokal) dan `/opt/bullying-server/` di VPS `157.66.35.68` (kode yang benar-benar jalan)
> - 7 artifact di `model_artifacts/` (dibuka langsung pakai `joblib` untuk cek parameter aslinya)
> - Dataset `C:\Code\dataset-bullying\` (3.000 WAV + manifest `Dataset_Verbal_Bullying.xlsx`)
> - Notebook training **`C:\Users\mmhdn\Downloads\training-model-bullying.ipynb`** (85 cell, Step 1–32): rujukan **kode** fase training
> - Google Drive: **"Rangkuman Run (Ver 2) Kaggle"**: rujukan **angka hasil** fase training
> - Draft artikel IJCDS terbaru di Drive (`#1571356870 - Deden Pradeka.pdf`): untuk memastikan angka yang dipakai konsisten
> - Hasil uji lokal di `whisper_local_test/results/`
> - Catatan memori project dari sesi-sesi sebelumnya
>
> **Cara merujuk:** fase training dirujuk sebagai **"notebook, Step X (cell Y)"**. Fase inference (prediksi) dirujuk sebagai **file, fungsi, dan nomor baris**.
>
> **⚠️ Penting soal angka:** semua angka hasil di dokumen ini memakai **Run Ver 2** (akurasi K-NN **91,00%**, k=11, bobot MFCC:TF-IDF = 1,5:1,0). Ini adalah run yang **menghasilkan model yang jalan di server** dan yang **dipakai di draft artikel**. Output yang tercetak di dalam file notebook di atas berasal dari run lain (label berbahasa Inggris, hasil 92,00%, k=5). Penjelasannya ada di [Bagian 3.0](#30-tentang-notebook--versi-run). **Kode**-nya identik, jadi notebook tetap sah dipakai sebagai rujukan logika.

---

## Daftar Isi

0. [Gambaran Besar (1 slide)](#0-gambaran-besar)
1. [Peta File & Fungsi: "logika X ada di mana?"](#1-peta-file--fungsi)
2. [FASE 1 — Dataset](#2-fase-1--dataset)
3. [FASE 2 — Training Model (offline, Kaggle)](#3-fase-2--training-model-offline-kaggle)
4. [FASE 3 — Artifact: jembatan training ke server](#4-fase-3--artifact-jembatan-training--server)
5. [FASE 4 — Inference/Prediksi (online, VPS)](#5-fase-4--inferenceprediksi-online-di-vps)
6. [Contoh Nyata: 1 audio ditelusuri dari awal sampai label](#6-contoh-nyata-1-audio-ditelusuri-tahap-demi-tahap)
7. [Hasil Evaluasi (angka untuk slide)](#7-hasil-evaluasi-angka-untuk-slide)
8. [⚠️ Temuan yang WAJIB kamu tahu sebelum presentasi](#8-️-temuan-yang-wajib-kamu-tahu-sebelum-presentasi)
9. [Usulan Urutan Slide PPT](#9-usulan-urutan-slide-ppt)
10. [Prediksi Pertanyaan Dosen + Jawaban](#10-prediksi-pertanyaan-dosen--jawaban)
11. [Kumpulan Link Gambar Referensi](#11-kumpulan-link-gambar-referensi)

---

## 0. Gambaran Besar

Sistem ini adalah **klasifikasi audio 5 kelas** (Normal, Ejekan, Ancaman, Makian, Pengucilan) yang menggabungkan **2 jalur fitur** (*dual-pathway feature fusion*):

| Jalur | Menangkap apa | Teknik | Dimensi akhir |
|---|---|---|---|
| **Jalur A — Akustik** | *Bagaimana* sesuatu diucapkan (nada, intonasi, energi, warna suara) | MFCC + Delta + Delta-Delta → statistik mean & std | **78** |
| **Jalur B — Linguistik** | *Apa* yang diucapkan (kata-kata) | Teks → TF-IDF (500) → TruncatedSVD | **100** |
| **Fusion** | Gabungan keduanya | StandardScaler per jalur → dikali bobot → digabung (concatenate) | **178** |
| **Classifier** | Memutuskan kelas | **K-Nearest Neighbors** (k=11, cosine, distance-weighted) | 5 kelas |

Alurnya terbagi jadi **dua dunia**:

```
FASE TRAINING (sekali, offline di Kaggle)                FASE INFERENCE (terus-menerus, online di VPS)
-----------------------------------------                --------------------------------------------
3.000 WAV + teks manifest                                Audio dari M5StickC (siswa bicara)
   → ekstrak MFCC (78)                                      → gabung potongan audio (stitching)
   → TF-IDF teks manifest (500) → SVD (100)                 → ekstrak MFCC (78)
   → scaling, bobot, fusion (178)                           → Whisper: audio → teks
   → GridSearchCV K-NN                                      → TF-IDF (500) → SVD (100)
   → simpan 7 ARTIFACT  ─────────────────────────────────→  → scaling, bobot, fusion (178)
                                                            → K-NN → label + confidence
                                                            → gate anti-halusinasi
                                                            → simpan ke database → dashboard guru
```

**Perbedaan kunci yang perlu ditekankan ke dosen:** saat training, teks diambil dari **naskah manifest** (kalimat yang dibacakan relawan). Saat prediksi nyata, teks berasal dari **hasil transkripsi Whisper** (ASR), karena di lapangan tidak ada naskah.

> 🖼️ **Gambar referensi untuk slide "gambaran besar" (early fusion):**
> - Diagram early fusion vs late fusion (Gambar 1): https://ar5iv.labs.arxiv.org/html/2209.00302
> - Paper klasik early vs late fusion, Snoek et al. 2005 (Gambar 1 = blok "feature extraction → combination → supervised learner"): https://isis-data.science.uva.nl/cgmsnoek/pub/snoek-earlylate-acm2005.pdf

---

## 1. Peta File & Fungsi

Tabel ini menjawab "logika untuk A ada di file apa, namanya apa". Nomor baris mengacu ke versi **VPS production** (untuk `model_service.py` dan `utterance_buffer.py`, versi lokal dan VPS **identik**, sudah dicek dengan `diff`).

| Logika | File | Fungsi / variabel | Baris |
|---|---|---|---|
| Lokasi folder artifact | `model_service.py` | `MODEL_DIR` | 9 |
| Sample rate 16 kHz, jumlah MFCC = 13 | `model_service.py` | `SAMPLE_RATE`, `N_MFCC` | 10–11 |
| Ambang (threshold) gate anti-halusinasi | `model_service.py` | `NO_SPEECH_PROB_THRESHOLD`, `AVG_LOGPROB_THRESHOLD`, `COMPRESSION_RATIO_THRESHOLD`, `MIN_CONFIDENCE_THRESHOLD` | 34–37 |
| Daftar frasa "salah dengar" Whisper (kosmetik) | `model_service.py` | `COMMON_MISHEARD_PHRASES` | 45–55 |
| Load 7 artifact + load model Whisper | `model_service.py` | `load_artifacts()` | 67–88 |
| Ekstraksi MFCC + Delta + Delta2 → 78 dim | `model_service.py` | `extract_mfcc_features()` | 91–102 |
| Pembersihan teks | `model_service.py` | `clean_text()` | 105–109 |
| Speech-to-text (Whisper + VAD) | `model_service.py` | `transcribe_audio()` | 112–132 |
| **Pipeline prediksi utama** (fusion + K-NN + gate) | `model_service.py` | `predict()` | 135–201 |
| Fusion vektor (`np.hstack`) | `model_service.py` | di dalam `predict()` | 152 |
| K-NN memutuskan label | `model_service.py` | `_knn_model.predict()` | 154–155 |
| Confidence = probabilitas tertinggi | `model_service.py` | `_knn_model.predict_proba()` | 157–161 |
| Gate: label dipaksa "Normal" | `model_service.py` | blok `is_no_speech / is_hallucinated / is_low_confidence` | 163–185 |
| Menyambung potongan audio 1 kalimat | `utterance_buffer.py` | `add_chunk()`, `finalize()` | 46–69 |
| Buang pre-roll duplikat 0,5 s | `utterance_buffer.py` | `PRE_SAMPLES_BYTES` | 19 |
| Model di-load saat server start | `server.py` (VPS) | `model_service.load_artifacts()` | 33 |
| Endpoint penerima audio | `server.py` (VPS) | `@app.post("/predict")` → `predict_endpoint()` | 171 |
| Panggil pipeline ML (di thread terpisah) | `server.py` (VPS) | `asyncio.to_thread(model_service.predict, filepath)` | 204 |
| Simpan hasil ke database | `database.py` (VPS) | `insert_detection()` | 9 |
| Bobot fusion | `model_artifacts/feature_weights.json` | `w_mfcc`, `w_tfidf` | — |
| Model K-NN terlatih | `model_artifacts/knn_model_v3.joblib` | objek `KNeighborsClassifier` | — |
| Uji perbandingan Whisper (akurasi end-to-end) | `whisper_local_test/compare_backend_classification.py` | — | — |
| Uji gate dengan audio non-ucapan | `whisper_local_test/test_hallucination_gate.py` | — | — |

### 1.1 Fase training: `training-model-bullying.ipynb`

| Logika | Step (cell) | Fungsi / variabel kunci |
|---|---|---|
| Cek versi library (scikit-learn 1.6.1, librosa 0.11.0) | sebelum Step 1 (cell 1) | — |
| Import library, `RANDOM_STATE = 42` | Step 1 (cell 3–4) | `RANDOM_STATE` |
| Path dataset & peta sheet → label | Step 2 (cell 6) | `AUDIO_DIR`, `MANIFEST_PATH`, `CLASS_SHEET_MAP` |
| Baca manifest Excel (5 sheet, 1 per kelas) | Step 3 (cell 8) | `load_manifest()` |
| Cek kolom status rekaman "DONE" | Step 3 (cell 9) | `status_check` |
| Cocokkan file WAV ↔ baris manifest | Step 4 (cell 11) | `filename_to_path`, `df` |
| Validasi format audio (50 sampel acak) | Step 5 (cell 13) | `validate_audio()` |
| **Jalur A: ekstraksi MFCC → 78 dim** | Step 6 (cell 15) | `extract_mfcc_features()`, `mfcc_matrix` |
| **Jalur B: pembersihan teks manifest** | Step 7 (cell 17) | `clean_text()`, `df["text_clean"]` |
| Encode label teks → angka | Step 8 (cell 19) | `label_encoder` |
| **Split stratified 80/20 (kelas × bahasa)** | Step 9 (cell 21) | `df["strata"]`, `train_test_split()` |
| **TF-IDF di-fit hanya pada data latih** | Step 10 (cell 23) | `tfidf`, `tfidf_train`, `tfidf_test` |
| Scaling + fusion awal (578 dim) | Step 11 (cell 25) | `scaler_mfcc`, `scaler_tfidf`, `X_train` |
| Cek imbalance, SMOTE bersyarat | Step 12 (cell 27) | `imbalance_ratio`, `IMBALANCE_THRESHOLD = 1.5` |
| GridSearchCV K-NN baseline | Step 13 (cell 29) | `knn_param_grid`, `cv`, `knn_grid` |
| GridSearchCV SVM baseline | Step 14 (cell 31) | `svm_param_grid`, `svm_grid` |
| Evaluasi + tabel metrik | Step 15 (cell 33–34) | `evaluate_model()` |
| Confusion matrix baseline | Step 16 (cell 36) | — |
| Akurasi per bahasa | Step 17 (cell 38) | — |
| Simpan artifact baseline | Step 18 (cell 40) | `joblib.dump(...)` |
| **TruncatedSVD: coba 20/50/100/150 komponen** | Step 19 (cell 43–44) | `svd_components_options`, `SVD_N_COMPONENTS = 100` |
| Fusion v2 (MFCC + SVD = 178 dim) | Step 20 (cell 46) | `scaler_tfidf_svd`, `X_train_v2` |
| GridSearchCV K-NN v2 | Step 21 (cell 48) | `knn_grid_v2` |
| **Eksperimen bobot fitur** | Step 22 (cell 50) | `weight_options`, `cross_val_score()` |
| **Model final K-NN v3** (bobot terbaik + GridSearch ulang) | Step 22 (cell 51) | `W_MFCC`, `W_TFIDF`, `knn_grid_v3`, `knn_model_v3` |
| Tabel perbandingan semua versi | Step 23 (cell 53–54) | `final_comparison` |
| **Simpan artifact final** (SVD, scaler, K-NN v3, bobot) | Step 24 (cell 56) | `feature_weights.json` |
| Grafik perbandingan (bar chart) | cell 58–68 | — |
| Ablation: Jalur A saja (MFCC) | Step 25 (cell 70) | `knn_model_A`, `svm_model_A` |
| Ablation: Jalur B saja (TF-IDF) | Step 26 (cell 72) | `knn_model_B`, `svm_model_B` |
| Tabel Jalur A vs B vs Fusion | Step 27 (cell 74) | `svm_model_fusion`, `path_comparison` |
| MCC | Step 28 (cell 76) | `matthews_corrcoef()` |
| Inference time per sampel | Step 29 (cell 78) | `measure_inference_time()` |
| Uji 2 kasus grey-area | Step 30 (cell 80) | `predict_grey_area()` |
| Simpan artifact eksperimen tambahan | Step 31 (cell 82) | — |
| Confusion matrix model terbaik | Step 32 (cell 84) | — |

---

## 2. FASE 1 — Dataset

**Kode terkait:** notebook Step 2–5 (cell 6–13).

### 2.1 Isi dataset
- **3.000 file WAV**, format **16 kHz, 16-bit, mono**, durasi ±2 detik (sesuai panduan di sheet `OVERVIEW` manifest).
- **5 kelas × 3 ragam bahasa × 200 kalimat** = 3.000.
  - Kelas: Normal (K0), Ejekan (K1), Ancaman (K2), Makian (K3), Pengucilan (K4)
  - Bahasa: `ID-FORMAL`, `ID-GAUL`, `SU-SUNDA`
- Dikumpulkan lewat **role-play**: relawan membacakan kalimat panduan, jadi audio dan teks tercipta bersamaan (disebut "Opsi C" di catatan project). Tool perekam: `C:\Code\dataset-bullying\dataset_recorder.html`.
- **Seimbang sempurna**: 600 file per kelas (sudah dicek di folder `audio/<kelas>/`).

### 2.2 Struktur folder & penamaan file
```
dataset-bullying/
├── Dataset_Verbal_Bullying.xlsx      ← manifest (6 sheet: OVERVIEW + 1 sheet per kelas)
└── audio/
    ├── ancaman/     (600)  → ancaman_ID-FORMAL_SD_001.wav ...
    ├── ejekan/      (600)
    ├── makian/      (600)
    ├── normal/      (600)
    └── pengucilan/  (600)
```
Format nama: `[kelas]_[bahasa]_[jenjang]_[nomor].wav`.

**Cara notebook menghubungkan audio ↔ teks ↔ label:**
1. `load_manifest()` (Step 3, cell 8) membaca 5 sheet manifest (`K0 - Normal` s.d. `K4 - Pengucilan`). **Label diambil dari nama sheet** lewat `CLASS_SHEET_MAP`. Baris judul seksi (mis. "▶ ID-FORMAL (200 kalimat)") otomatis terbuang karena kolom bahasanya kosong.
2. Step 4 (cell 11) mencari semua `.wav` secara rekursif, lalu mencocokkan **nama file** dengan kolom "Nama File" di manifest → setiap baris punya `filepath` + `text` + `class` + `language`. Hasil: 3.000 data siap pakai.
3. Step 5 (cell 13) mengecek 50 file acak: semuanya 16 kHz mono (0 masalah).

### 2.3 Contoh isi manifest (untuk slide)

| Kelas | ID-FORMAL | ID-GAUL | SU-SUNDA |
|---|---|---|---|
| Normal | "Selamat pagi, apa kabar kamu hari ini?" | "Lu keliatan fresh banget hari ini!" | "Hayu urang diajar bareng sore ieu!" |
| Ejekan | "Kamu memang gendut sekali!" | "Muka lo jelek banget!" | "Kulit maneh poék pisan!" |
| Ancaman | "Awas kamu nanti!" | "Diem lo, ato lo bakal nyesel!" | "Maneh bakal kaduhung geus ngomong kitu!" |
| Makian | "Dasar anjing!" | "Dasar bego!" | "Nyebelin maneh!" |
| Pengucilan | "Pergi sana, kamu tidak diajak!" | "Kita ga butuh lo di sini!" | "Ulah nyaruakeun jeung urang-urang!" |

### 2.4 Pembagian data (split): Step 9 (cell 21)
```python
df["strata"] = df["class"] + "_" + df["language"]          # mis. "Makian_ID-GAUL"
train_idx, test_idx = train_test_split(df.index, test_size=0.2,
                                       stratify=df["strata"], random_state=42)
```
- **Stratified split** berdasarkan **kombinasi kelas × bahasa** (15 kombinasi).
- **80% latih = 2.400** (160 per kombinasi), **20% uji = 600** (40 per kombinasi).
- Terverifikasi dari artifact: model K-NN menyimpan tepat **2.400 sampel latih, 480 per kelas** (`knn_model_v3.joblib → _fit_X.shape = (2400, 178)`).
- Rasio ketidakseimbangan = 1,00 → **SMOTE tidak dipakai** (Step 12, cell 27: SMOTE hanya aktif jika rasio > `IMBALANCE_THRESHOLD = 1.5`).
- Catatan: sheet `OVERVIEW` manifest menulis rencana awal 80/10/10, tapi yang **benar-benar dijalankan** di notebook adalah **80/20**.

> 🖼️ **Gambar referensi:**
> - Ilustrasi stratified K-fold (warna = kelas, proporsi kelas dijaga di tiap fold): https://scikit-learn.org/stable/_images/sphx_glr_plot_cv_indices_007.png
> - Contoh bentuk gelombang & spektrogram ucapan: https://upload.wikimedia.org/wikipedia/commons/a/a9/Praat-spectrogram-tatata.png

---

## 3. FASE 2 — Training Model (offline, Kaggle)

Dikerjakan di notebook **`training-model-bullying.ipynb`** (Kaggle, CPU Intel Xeon, RAM 31 GB, scikit-learn 1.6.1, librosa 0.11.0). Notebook ini **tidak memakai Whisper**. Teks diambil langsung dari manifest (lihat markdown di cell 0).

### 3.0 Tentang notebook & versi run

Notebook ini sudah dijalankan **lebih dari sekali**. Ada dua run yang perlu dibedakan:

| | **Run Ver 2 (dipakai)** | Run yang output-nya tercetak di file notebook |
|---|---|---|
| Nama label | Indonesia (Ancaman, Ejekan, Makian, Normal, Pengucilan) | Inggris (Threat, Mocking, Insulting, Normal, Exclusion) |
| K-NN final | cosine, **k=11**, bobot **1,5 : 1,0** → **91,00%** | cosine, k=5, bobot 1,0 : 0,5 → 92,00% |
| Dipakai di server (VPS)? | **Ya** | Tidak |
| Dipakai di draft artikel? | **Ya** (91,00%, MCC 0,888, SVM 94,67%) | Tidak |

**Kenapa hasilnya bisa beda padahal kodenya sama?** Pembagian data di Step 9 di-stratify memakai teks `strata` (mis. `"Makian_ID-GAUL"` vs `"Insulting_ID-GAUL"`). Begitu nama label diganti, urutan kelompoknya ikut berubah. Akibatnya, walau `random_state=42` sama, **600 data uji yang terpilih berbeda**. Data uji yang berbeda menghasilkan angka dan hyperparameter terbaik yang sedikit berbeda.

**Bukti bahwa Run Ver 2 = model di server** (dicek 26 Oktober 2026): kode notebook dijalankan ulang di laptop dengan label Indonesia. Hasilnya `scaler_mfcc` **identik** dengan artifact di server, dan model `knn_model_v3.joblib` dari server mendapat **tepat 91,00% / F1-macro 90,96%** pada 600 data uji itu, sama persis dengan Rangkuman Ver 2.

> **Saat presentasi:** tunjukkan **kode** dari notebook (Step/cell di bawah), tapi pakai **angka Run Ver 2**. Kalau dosen membuka output di notebook dan melihat 92%, jawabannya ada di paragraf di atas.

### 3.1 Jalur A — Ekstraksi fitur akustik MFCC (78 dimensi)

**Apa itu MFCC?** Mel-Frequency Cepstral Coefficients: representasi ringkas "warna suara" per potongan waktu kecil (frame), dengan skala frekuensi yang meniru telinga manusia (skala Mel).

**Langkah standar MFCC** (dikerjakan otomatis oleh `librosa`):
1. Audio dipotong jadi frame-frame kecil yang saling tumpang tindih (*framing*), tiap frame diberi *window* (Hann)
2. FFT: tiap frame diubah ke domain frekuensi (spektrum)
3. Spektrum dilewatkan ke *Mel filterbank* (filter segitiga, rapat di frekuensi rendah, renggang di frekuensi tinggi)
4. Logaritma (meniru persepsi kekerasan suara oleh telinga)
5. DCT → diambil **13 koefisien** pertama

**Yang dilakukan di project ini:** notebook **Step 6 (cell 15)** → `extract_mfcc_features()`. Fungsi ini **disalin persis** ke server di `model_service.py` baris 91–102, supaya fitur saat prediksi dihitung dengan cara yang sama seperti saat training.
```python
y, _   = librosa.load(filepath, sr=16000, mono=True)       # baca audio 16 kHz mono
mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)       # 13 koefisien × T frame
delta  = librosa.feature.delta(mfcc)                       # perubahan MFCC antar frame (kecepatan)
delta2 = librosa.feature.delta(mfcc, order=2)              # perubahan dari delta (percepatan)
# untuk masing-masing (mfcc, delta, delta2): ambil mean & std di sepanjang waktu
# → 3 matriks × 2 statistik × 13 koefisien = 78 angka
```

**Kenapa pakai mean & std (statistical pooling)?** Durasi tiap audio berbeda-beda (jumlah frame T berbeda), sedangkan K-NN butuh vektor dengan panjang **tetap**. Mean dan std merangkum seluruh frame menjadi 78 angka, berapa pun durasinya.

**Urutan 78 angka:** `[mean MFCC(13), std MFCC(13), mean Δ(13), std Δ(13), mean ΔΔ(13), std ΔΔ(13)]`

**Kenapa Delta & Delta-Delta?** MFCC saja hanya potret statis per frame. Delta menangkap **dinamika** (perubahan nada/intonasi), penting untuk membedakan ucapan yang mengancam/membentak dari ucapan biasa.

Parameter default librosa yang berlaku (tidak diubah di kode): `n_fft=2048`, `hop_length=512` (=32 ms di 16 kHz), `n_mels=128`, window Hann. Contoh: audio 1,365 detik → **43 frame**.

> 🖼️ **Gambar referensi MFCC:**
> - Tutorial bergambar lengkap (sinyal → pre-emphasis → filterbank → MFCC), sangat cocok untuk slide: https://haythamfayek.com/2016/04/21/speech-processing-for-machine-learning.html
>   - Sinyal audio mentah: https://haythamfayek.com/assets/posts/post1/time_signal.jpg
>   - Mel filterbank (filter segitiga): https://haythamfayek.com/assets/posts/post1/mel_filters.jpg
>   - Spektrogram filter bank: https://haythamfayek.com/assets/posts/post1/filter_banks.jpg
>   - Hasil MFCC: https://haythamfayek.com/assets/posts/post1/mfcc.jpg
> - Kurva skala Mel vs Hertz: https://upload.wikimedia.org/wikipedia/commons/a/aa/Mel-Hz_plot.svg
> - Plot MFCC dari dokumentasi librosa: https://librosa.org/doc/0.10.2/_images/librosa-feature-mfcc-1_00.png (halaman: https://librosa.org/doc/0.10.2/generated/librosa.feature.mfcc.html)
> - Plot MFCC, Delta, Delta-Delta (librosa): https://librosa.org/doc/latest/_images/librosa-feature-delta-1.png
> - Ilustrasi framing/windowing STFT: https://upload.wikimedia.org/wikipedia/commons/9/97/STFT_-_windows-en.svg

### 3.2 Jalur B — Fitur linguistik TF-IDF (500 dimensi)

**Sumber teks saat training:** kolom kalimat di manifest (naskah), **bukan** hasil Whisper.

**Pembersihan teks:** notebook **Step 7 (cell 17)** → `clean_text()`, disalin persis ke `model_service.py` baris 105–109. Isinya: huruf kecil → semua karakter selain `a-z 0-9` diganti spasi → spasi ganda dirapikan. Contoh: `"Selamat pagi, apa kabar kamu hari ini?"` → `"selamat pagi apa kabar kamu hari ini"`; `"Dasar bego!"` → `"dasar bego"`.

**TF-IDF:** notebook **Step 10 (cell 23)**:
```python
tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
tfidf_train = tfidf.fit_transform(df_train["text_clean"]).toarray()   # fit HANYA di data latih
tfidf_test  = tfidf.transform(df_test["text_clean"]).toarray()        # data uji cuma di-transform
```
Parameter efektif (dibaca dari `tfidf_vectorizer.joblib`):
- `max_features=500` → hanya 500 kata/frasa paling sering yang dipakai sebagai kosakata
- `ngram_range=(1, 2)` → unigram (`"bego"`) **dan** bigram (`"dasar bego"`, `"kamu tidak"`)
- `norm='l2'`, `smooth_idf=True`, `sublinear_tf=False`, tanpa stopword
- **Di-fit hanya pada data latih** (supaya tidak ada kebocoran informasi dari data uji)
- Contoh kosakata nyata dari artifact: `hayu, urang, kelas, maneh, kamu tidak, tidak pantas, dasar, ga tau, lo, anjing, bangsat, bego, babaturan, ...` (campuran Formal, Gaul, Sunda)

**Rumus singkat** (versi scikit-learn):
- TF = berapa kali kata muncul di kalimat itu
- IDF = `ln((1 + N) / (1 + df)) + 1` → kata yang muncul di banyak kalimat (mis. "kamu") bobotnya kecil; kata khas (mis. "bego") bobotnya besar
- TF-IDF = TF × IDF, lalu vektor dinormalisasi L2 (panjangnya jadi 1)

> 🖼️ **Gambar referensi TF-IDF:**
> - Plot fungsi IDF (Wikipedia): https://upload.wikimedia.org/wikipedia/commons/0/05/Plot_IDF_functions.png
> - Penjelasan + contoh perhitungan: https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/
> - Dokumentasi resmi `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

### 3.3 Scaling (StandardScaler) per jalur

Setiap jalur dinormalisasi terpisah dengan **StandardScaler**: `z = (x − rata-rata) / standar_deviasi` (rata-rata & std dihitung dari data latih dengan `fit_transform`, data uji hanya `transform`).

- Fusion awal: notebook **Step 11 (cell 25)**. `scaler_mfcc = StandardScaler()` untuk MFCC, dan `scaler_tfidf = StandardScaler(with_mean=False)` untuk TF-IDF 500 dim (tanpa pengurangan rata-rata supaya nilai nol tetap nol).
- Fusion final: notebook **Step 20 (cell 46)**. `scaler_tfidf_svd = StandardScaler()` untuk TF-IDF hasil SVD (100 dim). `scaler_mfcc` tetap yang sama.

**Kenapa wajib?** MFCC punya rentang angka besar (contoh nyata: −233, 78, −17), sedangkan TF-IDF berkisar 0–1. Tanpa scaling, jalur MFCC akan "mendominasi" jarak di K-NN hanya karena angkanya besar, bukan karena lebih informatif.

Artifact: `scaler_mfcc.joblib` (78 fitur), `scaler_tfidf_svd.joblib` (100 fitur).

> 🖼️ **Gambar referensi scaling:**
> - Efek z-score normalization terhadap algoritma berbasis jarak: https://upload.wikimedia.org/wikipedia/commons/7/77/The_effect_of_z-score_normalization_on_k-means_clustering.svg
> - Perbandingan berbagai scaler (scikit-learn): https://scikit-learn.org/stable/_images/sphx_glr_plot_all_scaling_001.png

### 3.4 Model awal (baseline): fusion 578 dimensi

- Fusion awal = MFCC 78 + TF-IDF 500 = **578 dimensi** (Step 11, cell 25: `X_train = np.hstack([mfcc_train_scaled, tfidf_train_scaled])`)
- Tuning hyperparameter: **GridSearchCV**, **5-fold stratified cross-validation** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), metrik **F1-macro**
- Kandidat yang dicoba:
  - **K-NN** (Step 13, cell 29, `knn_param_grid`): `n_neighbors` ∈ {3, 5, 7, 9, 11} × `metric` ∈ {euclidean, manhattan, cosine} × `weights` ∈ {uniform, distance} = **30 kombinasi × 5 fold**
  - **SVM** (Step 14, cell 31, `svm_param_grid`): `C` ∈ {0,1; 1; 10} × `kernel` ∈ {linear, rbf} × `gamma` ∈ {scale, auto} = 12 kombinasi
- Evaluasi: `evaluate_model()` (Step 15, cell 33) → accuracy, precision/recall/F1 macro
- Hasil terbaik (Run Ver 2):
  - **K-NN baseline**: `metric=manhattan, n_neighbors=7, weights=distance` (CV F1 = 0,8705) → akurasi uji **85,67%**
  - **SVM baseline** (pembanding): `C=10, gamma=scale, kernel=rbf` (CV F1 = 0,9492) → akurasi uji **94,67%**
- Gap K-NN vs SVM = **9 poin**. Inilah alasan dilakukan penyempurnaan di langkah berikutnya.

> 🖼️ **Gambar referensi:**
> - Alur GridSearch + Cross-Validation (scikit-learn): https://scikit-learn.org/stable/_images/grid_search_workflow.png
> - Ilustrasi 5-fold cross-validation: https://scikit-learn.org/stable/_images/grid_search_cross_validation.png
> - Alternatif (Wikipedia): https://upload.wikimedia.org/wikipedia/commons/b/b5/K-fold_cross_validation_EN.svg

### 3.5 Penyempurnaan 1 — TruncatedSVD (TF-IDF 500 → 100)

**Masalah:** vektor TF-IDF 500 dimensi itu **sangat jarang (sparse)**. Satu kalimat pendek hanya mengisi 2–6 dari 500 kolom, sisanya nol. K-NN bekerja buruk di ruang berdimensi tinggi yang sparse (*curse of dimensionality*): jarak antar titik jadi mirip semua.

**Solusi:** **TruncatedSVD** (dikenal juga sebagai **LSA, Latent Semantic Analysis**) memadatkan 500 dimensi menjadi **100 "topik laten"** yang padat. Kata-kata yang sering muncul bersama digabung ke dimensi yang sama. Notebook memilih TruncatedSVD (bukan PCA biasa) karena bisa langsung bekerja di data sparse (markdown cell 42).

**Kode:** notebook **Step 19 (cell 43)** mencoba `n_components` ∈ {20, 50, 100, 150}, lalu **cell 44** menetapkan `SVD_N_COMPONENTS = 100` dan `svd.fit_transform(tfidf_train)` (fit di data latih saja). **Step 20 (cell 46)** membuat fusion v2, dan **Step 21 (cell 48)** menjalankan GridSearchCV ulang.

| Komponen SVD | Variance explained |
|---|---|
| 20 | 0,257 |
| 50 | 0,424 |
| **100 (dipilih)** | **0,589** |
| 150 | 0,705 |

- Parameter asli artifact `tfidf_svd.joblib`: `n_components=100, algorithm='randomized', random_state=42`; variance explained = **0,5895** (cocok dengan tabel).
- Ruang fusion v2 = 78 + 100 = **178 dimensi**.
- K-NN dilatih ulang: `metric=cosine, k=7, weights=distance` → akurasi **87,33%** (naik 1,66 poin).

> 🖼️ **Gambar referensi SVD/LSA:**
> - Ilustrasi reduced/truncated SVD (matriks dipotong ke k komponen): https://upload.wikimedia.org/wikipedia/commons/c/c4/Reduced_Singular_Value_Decompositions.svg
> - Visualisasi SVD (Wikipedia): https://upload.wikimedia.org/wikipedia/commons/b/bb/Singular-Value-Decomposition.svg
> - Penjelasan LSA, Stanford IR Book: https://nlp.stanford.edu/IR-book/html/htmledition/latent-semantic-indexing-1.html
> - Dokumentasi `TruncatedSVD`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html

### 3.6 Penyempurnaan 2 — Feature Weighting (bobot MFCC : TF-IDF)

Setelah scaling, vektor MFCC dikali `w_mfcc` dan vektor TF-IDF-SVD dikali `w_tfidf` sebelum digabung. Bobot lebih besar = jalur itu lebih berpengaruh terhadap jarak K-NN.

**Kode:** notebook **Step 22 (cell 50)**. Untuk tiap pasangan bobot di `weight_options`, K-NN (dengan hyperparameter terbaik Step 21) dinilai pakai `cross_val_score` 5-fold **hanya di data latih**. Data uji tidak disentuh saat memilih bobot, jadi evaluasi akhir tetap adil.
```python
X_train_weighted = np.hstack([mfcc_train_scaled * w_mfcc, tfidf_train_svd_scaled * w_tfidf])
scores = cross_val_score(KNeighborsClassifier(**knn_grid_v2.best_params_), X_train_weighted, y_train, cv=cv, scoring="f1_macro")
```

| w_mfcc | w_tfidf | CV F1-macro (mean) | std |
|---|---|---|---|
| **1,5** | **1,0** | **0,9111** | 0,0077 |
| 2,0 | 1,0 | 0,9080 | 0,0077 |
| 1,0 | 0,5 | 0,9080 | 0,0077 |
| 3,0 | 1,0 | 0,8914 | 0,0123 |
| 1,0 | 1,0 | 0,8784 | 0,0046 |
| 2,0 | 0,5 | 0,8748 | 0,0120 |

**Interpretasi:** jalur akustik lebih informatif daripada jalur teks (didukung juga oleh eksperimen Jalur A vs B di Bagian 7.3), sehingga MFCC diberi bobot 1,5×.

**Insight menarik untuk slide:** baris `2,0 : 1,0` dan `1,0 : 0,5` skornya **persis sama** (0,907998). Ini bukan kebetulan. Metrik K-NN-nya **cosine**, yang hanya melihat **arah** vektor, bukan panjangnya. Mengalikan seluruh vektor dengan konstanta (2,0:1,0 = 2 × (1,0:0,5)) tidak mengubah arah. Jadi yang menentukan hanyalah **rasio** bobot MFCC terhadap TF-IDF. Bobot terpilih = rasio **1,5 : 1**.

### 3.7 Model final: K-NN + SVD + Weighting

Notebook **Step 22 (cell 51)**: bobot terbaik diambil dari tabel (`W_MFCC`, `W_TFIDF`), fitur latih & uji dikali bobot itu, lalu **GridSearchCV dijalankan ulang** (`knn_grid_v3`, grid yang sama 30 kombinasi) → **model final `knn_model_v3`**:

| Parameter | Nilai | Arti |
|---|---|---|
| `n_neighbors` | **11** | lihat 11 tetangga terdekat |
| `metric` | **cosine** | jarak = 1 − cos(sudut antar vektor); yang dibandingkan "arah/pola", bukan besar angka |
| `weights` | **distance** | tetangga yang lebih dekat suaranya lebih besar (bobot = 1/jarak) |
| Data tersimpan | 2.400 × 178 | K-NN "menghafal" seluruh data latih (*lazy learner*) |

Hasil: **akurasi uji 91,00%, F1-macro 90,96%** (naik 5,33 poin dari baseline; gap ke SVM tinggal 3,67 poin).

**Cara K-NN memutuskan (untuk dijelaskan di slide):**
1. Hitung jarak cosine vektor baru (178 dim) ke **seluruh** 2.400 vektor latih
2. Ambil 11 yang terdekat
3. Tiap tetangga memberi "suara" untuk kelasnya dengan bobot `1/jarak`
4. Kelas dengan total suara terbesar = prediksi; `predict_proba` = proporsi suara per kelas → **confidence** = proporsi tertinggi

> 🖼️ **Gambar referensi K-NN:**
> - Ilustrasi klasik K-NN (k=3 vs k=5 bisa beda keputusan): https://upload.wikimedia.org/wikipedia/commons/e/e7/KnnClassification.svg
> - Animasi decision surface K-NN: https://upload.wikimedia.org/wikipedia/commons/7/78/KNN_decision_surface_animation.gif
> - Peta keputusan 1-NN vs 5-NN: https://upload.wikimedia.org/wikipedia/commons/5/52/Map1NN.png dan https://upload.wikimedia.org/wikipedia/commons/8/8c/Map5NN.png
> - K-NN `weights='uniform'` vs `'distance'` (scikit-learn): https://scikit-learn.org/stable/_images/sphx_glr_plot_classification_001.png (halaman: https://scikit-learn.org/stable/auto_examples/neighbors/plot_classification.html)
> - Penjelasan cosine vs euclidean: https://notes.kodekloud.com/docs/Vector-Database-for-GenAI/Vector-Similarity-Explained/Demo-Vector-Search-Metrics-in-2D/page
> - Dokumentasi `KNeighborsClassifier`: https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html

### 3.8 Export artifact
Semua objek hasil `fit` disimpan pakai `joblib` di dua tempat:
- **Step 18 (cell 40)**: `tfidf_vectorizer.joblib`, `scaler_mfcc.joblib`, `label_encoder.joblib` (+ model baseline `knn_model.joblib`, `svm_model.joblib`, `scaler_tfidf.joblib` yang **tidak** dipakai server)
- **Step 24 (cell 56)**: `tfidf_svd.joblib`, `scaler_tfidf_svd.joblib`, `knn_model_v3.joblib`, `feature_weights.json`

File-file itu lalu di-copy ke `model_artifacts/` di repo server (lihat Bagian 4). Markdown di cell 39 notebook sendiri sudah menuliskan rencana alur deployment-nya: *audio → MFCC → transkripsi Whisper → TF-IDF (pakai vectorizer yang disimpan) → fusion → scaling → K-NN predict → label*.

---

## 4. FASE 3 — Artifact: jembatan training ↔ server

Server **tidak melatih ulang apa pun**. Server hanya me-load 7 file ini sekali saat start (`load_artifacts()`, `model_service.py` baris 67–88; dipanggil di `server.py` VPS baris 33). Semua isi di bawah ini **dibaca langsung** dari file artifact.

| # | File | Dibuat di notebook | Isi (hasil inspeksi) | Dipakai di `predict()` baris |
|---|---|---|---|---|
| 1 | `knn_model_v3.joblib` | Step 24 (cell 56) | `KNeighborsClassifier(n_neighbors=11, metric='cosine', weights='distance')`, menyimpan 2.400 × 178 data latih | 154, 158 |
| 2 | `tfidf_vectorizer.joblib` | Step 18 (cell 40) | `TfidfVectorizer(max_features=500, ngram_range=(1,2))`, vocab 500 | 145 |
| 3 | `tfidf_svd.joblib` | Step 24 (cell 56) | `TruncatedSVD(n_components=100, random_state=42)`, matriks 100×500, variance 0,589 | 146 |
| 4 | `scaler_mfcc.joblib` | Step 18 (cell 40) | `StandardScaler`, 78 fitur | 140 |
| 5 | `scaler_tfidf_svd.joblib` | Step 24 (cell 56) | `StandardScaler`, 100 fitur | 147 |
| 6 | `label_encoder.joblib` | Step 18 (cell 40) | `LabelEncoder`: 0=Ancaman, 1=Ejekan, 2=Makian, 3=Normal, 4=Pengucilan (urut alfabet) | 155 |
| 7 | `feature_weights.json` | Step 24 (cell 56) | bobot fusion `w_mfcc` dan `w_tfidf` | 149–150 |

Selain itu, `load_artifacts()` juga me-load **model Whisper**: `WhisperModel("small", device="cpu", compute_type="int8")` (baris 86). Model ini diunduh dari internet (pretrained OpenAI, versi faster-whisper), **bukan** hasil training project ini.

Artifact di laptop dan di VPS **identik** (hash MD5 ketujuh file sama persis).

---

## 5. FASE 4 — Inference/Prediksi (online di VPS)

### 5.0 Sebelum masuk model: audio dari perangkat
(Konteks singkat, bukan bagian model.) M5StickC Plus2 merekam terus; jika volume (RMS) > `THR_VOICE=500`, ia merekam 0,5 s sebelum pemicu + hingga 3 s setelahnya, berhenti saat hening ±896 ms. Kalimat panjang dikirim dalam beberapa potongan dengan `utterance_id`, `seq`, `is_last` yang sama. (File firmware: `C:\Code\BullyingDetector\BullyingDetector.ino`, `logic.h`.)

### 5.1 Langkah 1 — Terima audio: `server.py` → `predict_endpoint()` (baris 171)
`POST /predict` (multipart) berisi `file`, `device_id`, `utterance_id`, `seq`, `is_last`.

### 5.2 Langkah 2 — Menyambung potongan audio: `utterance_buffer.py`
- `add_chunk()` (baris 46): buang header WAV 44 byte → ambil PCM. Untuk potongan lanjutan (`seq > 1`), **buang 0,5 s pertama** (`PRE_SAMPLES_BYTES = 8000 × 2`, baris 19) karena itu duplikat ekor potongan sebelumnya.
- Kalau `is_last=False` → server hanya menyimpan potongan ke buffer dan membalas `"buffered"` (`server.py` baris 185).
- `finalize()` (baris 62): gabungkan semua potongan jadi **1 WAV utuh** → disimpan ke `/opt/bullying-server/audio_received/` (`server.py` baris 188–197).
- **Kenapa penting untuk model?** Kalau tiap potongan ditranskripsi sendiri-sendiri, kata bisa terpotong di tengah → Whisper menghasilkan teks ngaco → TF-IDF salah.

### 5.3 Langkah 3 — Panggil pipeline: `server.py` baris 204
`await asyncio.to_thread(model_service.predict, filepath)`. Dijalankan di thread terpisah karena proses ML berat (CPU) supaya dashboard tidak ikut "macet".

### 5.4 Langkah 4 — Jalur A: MFCC (`predict()` baris 139–140)
```python
mfcc_vec    = extract_mfcc_features(filepath).reshape(1, -1)   # (1, 78)
mfcc_scaled = _scaler_mfcc.transform(mfcc_vec)                 # z-score pakai mean/std data latih
```
Persis sama dengan training (notebook Step 6 dan Step 11).

### 5.5 Langkah 5 — Speech-to-Text: Whisper (`transcribe_audio()`, baris 112–132)
```python
segments, _ = _whisper_model.transcribe(filepath, language="id", beam_size=5, vad_filter=True)
```
- **Whisper** = model ASR Transformer encoder–decoder dari OpenAI (audio → log-Mel spectrogram → encoder → decoder menulis teks). Versi yang dipakai: **faster-whisper** (implementasi CTranslate2, kuantisasi **int8**, lebih ringan dan cepat di CPU), ukuran **`small`**.
- `language="id"`: dipaksa Bahasa Indonesia. Sudah diuji (Agustus 2026): `"id"` memberi akurasi klasifikasi akhir **86%**, lebih baik daripada `"su"` (84%) dan openai-whisper (82%).
- `vad_filter=True`: **Silero VAD** membuang bagian tanpa ucapan **sebelum** didekode, sehingga Whisper tidak sempat "mengarang" teks dari noise.
- Selain teks, fungsi ini mengembalikan 3 angka diagnostik untuk gate: `no_speech_prob`, `avg_logprob`, `compression_ratio` (dirata-rata per segmen). Jika VAD tidak menemukan ucapan sama sekali → teks kosong dan `no_speech_prob = 1.0`.

> 🖼️ **Gambar referensi Whisper:**
> - **Diagram arsitektur resmi Whisper (paling bagus untuk slide):** https://raw.githubusercontent.com/openai/whisper/main/approach.png
> - Diagram arsitektur (Wikimedia): https://upload.wikimedia.org/wikipedia/commons/3/35/OpenAI_Whisper_architecture.png
> - Paper Whisper: https://cdn.openai.com/papers/whisper.pdf
> - Repo faster-whisper: https://github.com/SYSTRAN/faster-whisper
> - Repo Silero VAD (ada gambar/diagram di README): https://github.com/snakers4/silero-vad

### 5.6 Langkah 6 — Jalur B: teks → fitur (`predict()` baris 143–147)
```python
text_clean    = clean_text(transcript)                                # "Dasar Bego" → "dasar bego"
tfidf_vec     = _tfidf_vectorizer.transform([text_clean]).toarray()   # (1, 500)
tfidf_svd_vec = _tfidf_svd.transform(tfidf_vec)                       # (1, 100)
tfidf_scaled  = _scaler_tfidf_svd.transform(tfidf_svd_vec)            # z-score
```
Hanya `.transform()`, tidak ada `.fit()`: kosakata & bobot IDF tetap dari data latih. Kata yang tidak ada di 500 kosakata **diabaikan** (bernilai nol). Urutan ini sama persis dengan fungsi `predict_grey_area()` di notebook Step 30 (cell 80), yang juga menjadi "prototipe" logika prediksi server.

### 5.7 Langkah 7 — Fusion (`predict()` baris 149–152)
```python
fused = np.hstack([mfcc_scaled * w_mfcc, tfidf_scaled * w_tfidf])     # (1, 178)
```
Urutan: 78 kolom pertama = MFCC, 100 kolom berikutnya = teks (sama dengan `X_train_v3` di notebook Step 22, cell 51). Ini yang disebut **early fusion / feature-level fusion**: digabung **sebelum** masuk classifier (bukan menggabungkan dua keputusan model).

### 5.8 Langkah 8 — Klasifikasi K-NN (`predict()` baris 154–161)
```python
pred_encoded = _knn_model.predict(fused)[0]                           # misal 2
pred_label   = _label_encoder.inverse_transform([pred_encoded])[0]    # 2 → "Makian"
proba        = _knn_model.predict_proba(fused)[0]                     # [p_Ancaman, p_Ejekan, p_Makian, p_Normal, p_Pengucilan]
confidence   = float(np.max(proba))
```

### 5.9 Langkah 9 — Gate anti-halusinasi (`predict()` baris 163–185)
Pengaman **setelah** model memprediksi. Dicek **berurutan**, yang pertama terpenuhi menang, dan labelnya **dipaksa jadi "Normal"**:

| Urutan | Kondisi | Arti | `filtered_reason` |
|---|---|---|---|
| 1 | `no_speech_prob ≥ 0.6` **atau** teks kosong | tidak ada ucapan (ketukan, gesekan, hening) | `no_speech` (transkrip diganti `"noise"`) |
| 2 | `avg_logprob < -1.0` **atau** `compression_ratio > 2.4` | Whisper ragu/mengulang-ulang → kemungkinan halusinasi | `hallucinated_transcript` |
| 3 | `confidence < 0.3` | ada ucapan, tapi K-NN tidak yakin sama sekali | `low_confidence` |

Lalu ada langkah **kosmetik saja** (baris 190–191): bila teks persis "terima kasih", "subscribe", dsb. (`COMMON_MISHEARD_PHRASES`), yang **ditampilkan** diganti `"[transkrip tidak jelas]"`. Ini **tidak mengubah label**.

**Kenapa gate ini ada?** Mikrofon di kelas memicu rekaman untuk suara apa pun yang keras (meja digeser, tepuk tangan). Tanpa gate, K-NN tetap dipaksa memilih salah satu dari 5 kelas → banyak alarm palsu.

**Pelajaran dari insiden 11 Agustus 2026** (bagus untuk slide "kendala"): pernah dicoba menurunkan threshold `no_speech` ke 0,45 dan menambah gate frasa "terima kasih". Ternyata audio yang ditranskripsi "Terima kasih." sebenarnya berisi **"dasar tolol"** (Whisper salah dengar), dan label K-NN-nya (**Makian**) sudah **benar** karena jalur MFCC tetap menangkap pola suaranya. Perubahan itu justru menutupi bullying asli, jadi **di-revert**. Ini sekaligus bukti nyata manfaat fusion: walau teksnya salah, jalur akustik masih menyelamatkan prediksi.

### 5.10 Langkah 10 — Simpan & kirim balik (`server.py` baris 210 → `database.py` `insert_detection()`)
Disimpan ke tabel `detections` (SQLite): `timestamp, filename, transcript, predicted_label, confidence, client_ip, device_id, filtered_reason`. Respons JSON ke perangkat berisi label, confidence, transcript, dan 3 angka diagnostik Whisper. Dashboard guru membaca dari `/history` dan `/detection-stats`.

**Ringkasan bentuk data di tiap tahap (bagus untuk 1 slide):**
```
WAV (n sampel)
 ├─ MFCC (13×T) + Δ (13×T) + ΔΔ (13×T) → mean,std → (78) → scaler → ×w_mfcc ─┐
 └─ Whisper → "teks" → clean → TF-IDF (500) → SVD (100) → scaler → ×w_tfidf ─┤
                                                                            ↓
                                                       concat → (178) → K-NN(k=11, cosine)
                                                                            ↓
                                              proba (5) → label + confidence → GATE → DB
```

---

## 6. Contoh Nyata: 1 audio ditelusuri tahap demi tahap

Dijalankan hari ini memakai **kode & artifact production asli** (`model_service.py`), file `makian_ID-GAUL_SD_006.wav` (naskah: *"Dasar bego!"*):

| Tahap | Hasil nyata |
|---|---|
| Audio | 1,365 detik, 21.845 sampel @16 kHz |
| Matriks MFCC | 13 koefisien × 43 frame |
| Vektor MFCC (78), 6 nilai pertama | `[-233.26, 78.97, -17.22, 9.42, -21.0, -12.31]` |
| Setelah StandardScaler | `[0.41, -1.35, 0.17, -0.18, -1.18, -2.08]` |
| Transkrip Whisper | `"Dasar Bego"` (no_speech_prob 0,09; avg_logprob −0,372; compression_ratio 0,556; ±3,2 detik di laptop) |
| `clean_text` | `"dasar bego"` |
| TF-IDF (500) | hanya 2 kolom bernilai: `bego = 0.856`, `dasar = 0.517` (sisanya 498 nol → bukti sparse) |
| SVD (100), 6 nilai pertama | `[0.035, -0.02, -0.014, -0.045, 0.079, 0.042]` (padat) |
| Fusion | 178 dimensi |
| 11 tetangga terdekat | **11/11 berlabel Makian**, jarak cosine 0,00 – 0,56 |
| Probabilitas | Makian = 1,00, kelas lain = 0 |
| Gate | lolos semua (`filtered_reason = None`) |
| **Output akhir** | **`label: Makian, confidence: 1.0`** |

> ⚠️ **Catatan jujur:** tetangga pertama berjarak **0,00** karena file ini ternyata **termasuk data latih** (ia menemukan dirinya sendiri). Jadi contoh ini bagus untuk **menjelaskan mekanisme**, tapi jangan disajikan sebagai bukti akurasi. Bukti akurasi pakai angka data uji di Bagian 7. Script penelusuran: `C:\Users\mmhdn\AppData\Local\Temp\claude\C--Code-bullying-server\3e0f3779-7bcb-48f7-8e38-c6f2c2f9eee4\scratchpad\trace.py` (bisa dijalankan ulang ke file lain: `python -I trace.py <path_wav>`).

---

## 7. Hasil Evaluasi (angka untuk slide)

Semua dari 600 data uji (120 per kelas), sumber: **Run Ver 2** ("Rangkuman Run (Ver 2) Kaggle"; angka sama dengan draft artikel IJCDS). Kode yang menghasilkan tiap tabel: Step 15/23 (metrik), Step 32 (confusion matrix), Step 27 (ablation), Step 28 (MCC), Step 29 (waktu), Step 30 (grey-area).

### 7.1 Perjalanan peningkatan K-NN
| Model | Accuracy | Precision | Recall | F1-macro |
|---|---|---|---|---|
| K-NN baseline (578 dim, manhattan, k=7) | 85,67% | 86,56% | 85,67% | 85,74% |
| K-NN + SVD (178 dim, cosine, k=7) | 87,33% | 87,44% | 87,33% | 87,34% |
| **K-NN + SVD + Weighting (final, k=11)** | **91,00%** | **91,05%** | **91,00%** | **90,96%** |
| SVM baseline (pembanding, 578 dim) | 94,67% | 94,69% | 94,67% | 94,67% |

### 7.2 Per kelas (K-NN final)
| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Ancaman | 0,94 | 0,88 | 0,91 |
| Ejekan | 0,90 | 0,84 | **0,87 (terendah)** |
| Makian | 0,93 | 0,95 | **0,94 (tertinggi)** |
| Normal | 0,90 | 0,96 | 0,93 |
| Pengucilan | 0,88 | 0,92 | 0,90 |

Confusion matrix K-NN final (baris = aktual, kolom = prediksi):

| | Ancaman | Ejekan | Makian | Normal | Pengucilan |
|---|---|---|---|---|---|
| **Ancaman** | **106** | 1 | 3 | 4 | 6 |
| **Ejekan** | 1 | **101** | 3 | 8 | 7 |
| **Makian** | 1 | 2 | **114** | 1 | 2 |
| **Normal** | 1 | 4 | 0 | **115** | 0 |
| **Pengucilan** | 4 | 4 | 2 | 0 | **110** |

Kesalahan terbanyak: **Ejekan** salah ditebak Normal (8) dan Pengucilan (7). Ejekan sering diucapkan dengan nada santai/bercanda, sehingga mirip Normal.

### 7.3 Bukti fusion bermanfaat (ablation Jalur A vs B)
| Fitur | K-NN Acc | K-NN MCC | SVM Acc | SVM MCC |
|---|---|---|---|---|
| Jalur A saja (MFCC) | 87,33% | 0,844 | 92,33% | 0,905 |
| Jalur B saja (TF-IDF) | 75,17% | 0,690 | 82,67% | 0,784 |
| **Fusion** | **91,00%** | **0,888** | 96,83%* | 0,961 |

\*SVM dilatih ulang di ruang fusion 178 dim terbaik.

### 7.4 Kecepatan
Inference K-NN fusion: **2,71 ms/sampel** (SVM 0,70 ms). Catatan: ini **hanya** waktu classifier. Waktu end-to-end di server didominasi Whisper (±1,7 detik per audio di uji lokal faster-whisper; di lapangan termasuk antrean jika 2 perangkat mengirim bersamaan).

### 7.5 Uji grey-area
| Kasus | Ekspektasi | Fusion K-NN | Jalur B saja (teks) K-NN |
|---|---|---|---|
| "dasar bodoh" nada santai | Normal | **Normal (0,560) ✓** | Makian (1,000) ✗ |
| "mana tugasmu" nada mengancam | Ancaman | Normal (0,535) ✗ | Normal (0,518) ✗ |

Kasus 1 membuktikan fusion **mengoreksi** jalur teks (nada santai terdeteksi dari MFCC). Kasus 2 adalah keterbatasan: intonasi mengancam pada kalimat netral belum tertangkap.

### 7.6 Uji end-to-end dengan Whisper (bukan dari Kaggle, uji lokal 11 Agustus 2026)
50 file Sunda (10/kelas), memakai pipeline `predict()` lengkap (Whisper → fusion → K-NN → gate):
| Kondisi | Akurasi |
|---|---|
| openai-whisper, `id` | 82% |
| **faster-whisper, `id` (dipakai production)** | **86%** |
| faster-whisper, `su` | 84% |

Akurasi 86% < 91% karena di sini teks berasal dari **Whisper (bisa salah dengar)**, bukan naskah. Sumber: `whisper_local_test/results/compare_backend_classification_20260811_115454.csv`. (n=50, jadi selisih antar kondisi bisa sebagian karena kebetulan sampel.)

### 7.7 Data lapangan (SD, 13 Agustus 2026, di VPS)
163 deteksi: 158 Normal, 5 Ancaman. Dari 163 itu, **117** difilter `no_speech` dan **16** `hallucinated_transcript`, artinya sebagian besar pemicu rekaman di kelas memang **bukan ucapan** (noise), dan gate bekerja menyaringnya.

> 🖼️ **Gambar referensi evaluasi:**
> - Confusion matrix (contoh scikit-learn): https://scikit-learn.org/stable/_images/sphx_glr_plot_confusion_matrix_001.png
> - Confusion matrix multi-kelas (Wikipedia): https://upload.wikimedia.org/wikipedia/commons/2/25/Multi_Category_Confusion_Matrix.png
> - Precision vs recall (diagram klasik): https://upload.wikimedia.org/wikipedia/commons/2/26/Precisionrecall.svg
> - Rumus-rumus metrik dari confusion matrix: https://upload.wikimedia.org/wikipedia/commons/1/11/Confusion_Matrix_Metrics.png

---

## 8. ⚠️ Temuan yang WAJIB kamu tahu sebelum presentasi

Hal-hal ini saya temukan saat riset. **Belum ada yang saya ubah** (kode/VPS tidak disentuh). Sebaiknya didiskusikan dengan tim/pembimbing.

### Temuan #1 — Output di file notebook ≠ angka yang dipresentasikan
Output yang tercetak di `training-model-bullying.ipynb` berasal dari run berlabel bahasa Inggris (K-NN final 92,00%, k=5). Angka yang dipakai di dokumen ini, di server, dan di artikel adalah **Run Ver 2** (91,00%, k=11). Kodenya identik; bedanya hanya pada nama label, yang mengubah pembagian data uji (lihat [Bagian 3.0](#30-tentang-notebook--versi-run)). Kalau notebook akan ditunjukkan ke dosen, siapkan penjelasan ini, atau jalankan ulang notebook dengan label Indonesia supaya output-nya cocok.

### Temuan #2 — Hasil GridSearch sensitif terhadap lingkungan
Saat kode notebook dijalankan ulang di laptop (scikit-learn 1.9.0), split dan scaler-nya identik dengan Run Ver 2, tapi pilihan hyperparameter GridSearch bisa sedikit bergeser karena skor CV antar-kandidat sangat berdekatan (mis. selisih < 0,01). Akurasi akhirnya tetap di kisaran **91–92,5%**. Ini wajar, dan menjadi alasan untuk selalu memakai **artifact yang sudah disimpan**, bukan melatih ulang di server.

### Temuan #3 — Sumber teks training ≠ sumber teks production
Training memakai **naskah manifest** (teks sempurna), production memakai **transkrip Whisper** (bisa salah, apalagi untuk Sunda/gaul). Ini disebut *train–serve mismatch*. Dampaknya terlihat di uji end-to-end: 91% (naskah) vs 86% (Whisper). Ini **bukan bug**, tapi keterbatasan yang wajar dan layak disebut di bagian pembahasan, beserta ide perbaikannya (misal training ulang dengan teks hasil Whisper).

### Temuan #4 — Inkonsistensi angka SVM di dokumen rangkuman
Di "Rangkuman Run (Ver 2)" bagian 5.3 tertulis selisih *"91,00% berbanding 96,83%"*, sedangkan Tabel 7 memakai SVM **94,67%**. Keduanya benar tapi beda konfigurasi (96,83% = SVM dilatih ulang di 178 dim pada Step 27; 94,67% = SVM baseline 578 dim pada Step 14). Draft artikel memakai **94,67%**. **Pakai 94,67% di slide** agar konsisten dengan artikel, dan sebutkan konfigurasinya.

### Temuan #5 — Versi scikit-learn beda
Artifact dibuat (di-*pickle*) dengan scikit-learn **1.6.1** (tercatat di notebook cell 1), server memakai **1.9.0** (dicek di VPS). Sudah diputuskan diterima sejak Juli; risikonya hanya selisih numerik kecil. Cukup diketahui saja.

### Temuan #6 — Akurasi 91% diukur di data rekaman bersih
Data role-play direkam rapi (2 detik, jelas). Di lapangan ada noise kelas, anak-anak bicara bersamaan, jarak mikrofon berubah-ubah. Angka 91% adalah performa di kondisi **terkontrol**.

---

## 9. Usulan Urutan Slide PPT

| # | Judul slide | Isi utama (dari bagian) | Gambar referensi yang disarankan |
|---|---|---|---|
| 1 | Masalah & tujuan | Deteksi 5 jenis verbal bullying, 3 ragam bahasa | — |
| 2 | Arsitektur sistem end-to-end | Device → server → model → DB → dashboard (§0) | Early fusion (ar5iv 2209.00302 Gbr. 1) |
| 3 | Dataset | 3.000 WAV, 5×3×200, contoh kalimat, struktur folder (§2) | Spektrogram ucapan (Praat) |
| 4 | Split data | Stratified 80/20 per kelas×bahasa (§2.4) | `sphx_glr_plot_cv_indices_007.png` |
| 5 | Jalur A: MFCC | 5 langkah MFCC + Δ + ΔΔ + mean/std = 78 (§3.1) | Haytham Fayek: `mel_filters.jpg`, `mfcc.jpg`; `librosa-feature-delta-1.png` |
| 6 | Jalur B: Teks → TF-IDF | clean_text, unigram+bigram, 500 fitur (§3.2) | `Plot_IDF_functions.png` |
| 7 | Scaling & kenapa perlu | Contoh angka MFCC −233 vs TF-IDF 0,8 (§3.3) | `The_effect_of_z-score_normalization...svg` |
| 8 | Baseline K-NN vs SVM | 85,67% vs 94,67%, GridSearch 5-fold (§3.4) | `grid_search_workflow.png` |
| 9 | Penyempurnaan 1: SVD | 500 sparse → 100 padat, tabel variance (§3.5) | `Reduced_Singular_Value_Decompositions.svg` |
| 10 | Penyempurnaan 2: Weighting | Tabel bobot, 1,5:1,0 terbaik (§3.6) | — (pakai tabel) |
| 11 | Cara kerja K-NN | k=11, cosine, distance-weighted (§3.7) | `KnnClassification.svg`, `sphx_glr_plot_classification_001.png` |
| 12 | Artifact | 7 file, apa isinya (§4) | — (pakai tabel) |
| 13 | Alur prediksi real-time | Langkah 1–10 + nama file/fungsi (§5) | — (pakai diagram alur di §5.10) |
| 14 | Whisper + VAD | ASR, faster-whisper small int8, `language="id"` (§5.5) | `whisper/approach.png` |
| 15 | Gate anti-halusinasi | 3 gate berurutan + insiden "dasar tolol" (§5.9) | — |
| 16 | Contoh tracing 1 audio | Tabel §6 | — |
| 17 | Hasil evaluasi | Tabel §7.1, §7.2 + confusion matrix | `Multi_Category_Confusion_Matrix.png` |
| 18 | Bukti fusion | Ablation A/B/Fusion + grey-area (§7.3, §7.5) | — |
| 19 | Kenapa K-NN, bukan SVM | Non-parametrik (data baru tanpa training ulang) + interpretable (Rudin 2019) | — |
| 20 | Keterbatasan & rencana | Temuan #3, #6, kasus grey-area 2, mis-transkripsi Whisper | — |

---

## 10. Prediksi Pertanyaan Dosen + Jawaban

**Q: Kenapa K-NN, padahal SVM lebih akurat?**
A: SVM adalah **pembanding (baseline)**, bukan model utama. K-NN dipilih karena (1) **non-parametrik**: data insiden baru bisa langsung ditambahkan ke basis referensi tanpa optimisasi ulang (Cover & Hart, 1967, doi:10.1109/TIT.1967.1053964), dan (2) **interpretable by design**: setiap keputusan bisa ditelusuri ke 11 contoh tetangga yang nyata, penting untuk keputusan berisiko tinggi yang melibatkan anak (Rudin, 2019, doi:10.1038/s42256-019-0048-x). Gap juga sudah dipersempit dari 9 poin menjadi 3,67 poin lewat SVD + weighting.

**Q: Kenapa harus fusion? Kenapa tidak teks saja?**
A: Teks saja hanya 75,17%, MFCC saja 87,33%, fusion 91,00%. Contoh "dasar bodoh" dengan nada santai: jalur teks menebak Makian, fusion benar menebak Normal karena nada suara ikut dipertimbangkan.

**Q: Kenapa cosine, bukan euclidean?**
A: Dipilih GridSearchCV berdasarkan F1 cross-validation. Secara intuitif, cosine membandingkan **pola/arah** vektor, bukan besar angkanya, sehingga lebih tahan terhadap perbedaan volume/panjang ucapan.

**Q: Kenapa k=11?**
A: Hasil GridSearchCV (5-fold, F1-macro) pada ruang fitur berbobot. Ganjil membantu mengurangi seri; `weights=distance` membuat tetangga terdekat lebih berpengaruh.

**Q: Kenapa bobot MFCC 1,5 dan bagaimana memilihnya?**
A: Dipilih lewat 5-fold cross-validation **di data latih saja** (notebook Step 22, cell 50) dari 6 kandidat. Rasio 1,5:1 terbaik (CV F1 0,911). Karena metriknya cosine, yang berpengaruh hanya **rasio** bobot, makanya 2,0:1,0 dan 1,0:0,5 skornya identik.

**Q: Bagaimana kalau Whisper salah dengar?**
A: Jalur MFCC tetap jalan dari audio aslinya, jadi label masih bisa benar. Contoh nyata: "dasar tolol" ditranskripsi "Terima kasih." tapi label tetap Makian (benar). Ditambah gate yang memaksa "Normal" jika Whisper sendiri menandai hasilnya tidak meyakinkan.

**Q: Apakah ada data leakage?**
A: TF-IDF (Step 10), SVD (Step 19), dan scaler (Step 11 & 20) di-fit **hanya** pada data latih; data uji hanya di-`transform`. Pemilihan hyperparameter dan bobot memakai cross-validation di data latih. Data uji baru dipakai di evaluasi akhir. Split dilakukan stratified per kelas×bahasa (Step 9).

**Q: Kenapa SVD 100 komponen padahal variance cuma 58,9%?**
A: Trade-off: 150 komponen = 70,5% tapi dimensi lebih besar (K-NN makin lemah di dimensi tinggi). 100 adalah nilai umum untuk LSA dan secara empiris menaikkan akurasi K-NN dari 85,67% ke 87,33%.

**Q: Berapa lama satu prediksi?**
A: Classifier K-NN ±2,7 ms. End-to-end didominasi Whisper (±1,7 detik per audio di CPU, faster-whisper int8).

---

## 11. Kumpulan Link Gambar Referensi

Semua link di bawah sudah saya cek bisa diakses (HTTP 200) per 26 Oktober 2026. Gambar Wikimedia Commons berlisensi bebas (cantumkan sumber di slide).

### Konsep umum / fusion
- Early vs late fusion (Gambar 1): https://ar5iv.labs.arxiv.org/html/2209.00302
- Snoek et al. 2005, early vs late fusion: https://isis-data.science.uva.nl/cgmsnoek/pub/snoek-earlylate-acm2005.pdf
- Latihan visualisasi metode fusion: https://apxml.com/courses/intro-to-multimodal-ai/chapter-3-techniques-integrating-modalities/practice-visualizing-fusion-methods

### Audio & MFCC
- Tutorial MFCC bergambar: https://haythamfayek.com/2016/04/21/speech-processing-for-machine-learning.html
- ![Sinyal audio](https://haythamfayek.com/assets/posts/post1/time_signal.jpg)
- ![Sinyal setelah pre-emphasis](https://haythamfayek.com/assets/posts/post1/emphasized_time_signal.jpg)
- ![Mel filterbank](https://haythamfayek.com/assets/posts/post1/mel_filters.jpg)
- ![Filter bank spectrogram](https://haythamfayek.com/assets/posts/post1/filter_banks.jpg)
- ![MFCC](https://haythamfayek.com/assets/posts/post1/mfcc.jpg)
- ![Skala Mel vs Hz](https://upload.wikimedia.org/wikipedia/commons/a/aa/Mel-Hz_plot.svg)
- ![MFCC librosa](https://librosa.org/doc/0.10.2/_images/librosa-feature-mfcc-1_00.png)
- ![MFCC, Delta, Delta2 librosa](https://librosa.org/doc/latest/_images/librosa-feature-delta-1.png)
- ![Windowing STFT](https://upload.wikimedia.org/wikipedia/commons/9/97/STFT_-_windows-en.svg)
- ![Spektrogram ucapan](https://upload.wikimedia.org/wikipedia/commons/a/a9/Praat-spectrogram-tatata.png)

### Teks: TF-IDF & SVD
- ![Fungsi IDF](https://upload.wikimedia.org/wikipedia/commons/0/05/Plot_IDF_functions.png)
- ![Truncated SVD](https://upload.wikimedia.org/wikipedia/commons/c/c4/Reduced_Singular_Value_Decompositions.svg)
- ![SVD](https://upload.wikimedia.org/wikipedia/commons/b/bb/Singular-Value-Decomposition.svg)
- LSA (Stanford IR Book): https://nlp.stanford.edu/IR-book/html/htmledition/latent-semantic-indexing-1.html
- TF-IDF (GeeksforGeeks): https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/

### Scaling, training, evaluasi
- ![Efek z-score pada algoritma jarak](https://upload.wikimedia.org/wikipedia/commons/7/77/The_effect_of_z-score_normalization_on_k-means_clustering.svg)
- ![Perbandingan scaler](https://scikit-learn.org/stable/_images/sphx_glr_plot_all_scaling_001.png)
- ![Grid search workflow](https://scikit-learn.org/stable/_images/grid_search_workflow.png)
- ![5-fold CV](https://scikit-learn.org/stable/_images/grid_search_cross_validation.png)
- ![Stratified K-fold](https://scikit-learn.org/stable/_images/sphx_glr_plot_cv_indices_007.png)
- ![K-fold CV Wikipedia](https://upload.wikimedia.org/wikipedia/commons/b/b5/K-fold_cross_validation_EN.svg)
- ![Confusion matrix sklearn](https://scikit-learn.org/stable/_images/sphx_glr_plot_confusion_matrix_001.png)
- ![Confusion matrix multi-kelas](https://upload.wikimedia.org/wikipedia/commons/2/25/Multi_Category_Confusion_Matrix.png)
- ![Precision & recall](https://upload.wikimedia.org/wikipedia/commons/2/26/Precisionrecall.svg)
- ![Metrik confusion matrix](https://upload.wikimedia.org/wikipedia/commons/1/11/Confusion_Matrix_Metrics.png)

### K-NN
- ![Ilustrasi K-NN](https://upload.wikimedia.org/wikipedia/commons/e/e7/KnnClassification.svg)
- ![Animasi decision surface K-NN](https://upload.wikimedia.org/wikipedia/commons/7/78/KNN_decision_surface_animation.gif)
- ![1-NN](https://upload.wikimedia.org/wikipedia/commons/5/52/Map1NN.png)
- ![5-NN](https://upload.wikimedia.org/wikipedia/commons/8/8c/Map5NN.png)
- ![K-NN uniform vs distance](https://scikit-learn.org/stable/_images/sphx_glr_plot_classification_001.png)
- Cosine vs euclidean: https://notes.kodekloud.com/docs/Vector-Database-for-GenAI/Vector-Similarity-Explained/Demo-Vector-Search-Metrics-in-2D/page

### Whisper & VAD
- ![Arsitektur Whisper (resmi)](https://raw.githubusercontent.com/openai/whisper/main/approach.png)
- ![Arsitektur Whisper (Wikimedia)](https://upload.wikimedia.org/wikipedia/commons/3/35/OpenAI_Whisper_architecture.png)
- Paper Whisper: https://cdn.openai.com/papers/whisper.pdf
- Blog Whisper: https://openai.com/index/whisper/
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- Silero VAD: https://github.com/snakers4/silero-vad

### Dokumentasi library (untuk sitasi di slide)
- `KNeighborsClassifier`: https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
- `TruncatedSVD`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- `StandardScaler`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- Cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
- `librosa.feature.mfcc`: https://librosa.org/doc/0.10.2/generated/librosa.feature.mfcc.html

### Referensi ilmiah (justifikasi K-NN)
- Cover & Hart (1967), *Nearest neighbor pattern classification*: https://doi.org/10.1109/TIT.1967.1053964
- Rudin (2019), *Stop explaining black box machine learning models...*: https://doi.org/10.1038/s42256-019-0048-x
