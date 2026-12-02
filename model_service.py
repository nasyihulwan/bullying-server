import os
import re
import json
import numpy as np
import librosa
import joblib
from faster_whisper import WhisperModel

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model_artifacts")
SAMPLE_RATE = 16000
N_MFCC = 13

# Tiga gate independen, sengaja dipisah biar nggak saling menutupi:
# - NO_SPEECH_PROB_THRESHOLD: audio ini beneran ada speech-nya atau cuma noise?
#   (ketukan, gesekan, dst) — sinyal dari Whisper, tidak terkait opini classifier.
#   Cuma menangkap keheningan; noise yang ada energi tapi bukan ucapan jelas bisa lolos.
# - AVG_LOGPROB_THRESHOLD / COMPRESSION_RATIO_THRESHOLD: Whisper "mengarang" teks
#   (halusinasi umum, mis. "terima kasih") saat audionya noise/tidak jelas — dua nilai
#   ini bawaan Whisper sendiri untuk mendeteksi decode yang gagal/tidak yakin, dipakai
#   ulang di sini sebagai gate independen dari no_speech_prob.
# - MIN_CONFIDENCE_THRESHOLD: kalau ini speech asli tapi classifier-nya nggak yakin
#   sama sekali (confidence sangat rendah) — sengaja diset rendah (0.3) supaya
#   prediksi yang punya sinyal nyata (misal 0.45) tetap lolos, bukan ketutup lagi.
#
# PERNAH DICOBA & DI-REVERT (2026-08-11): sempat nurunin NO_SPEECH_PROB_THRESHOLD ke
# 0.45 + nambah gate BOILERPLATE_HALLUCINATIONS (daftar frasa "terima kasih" dkk),
# dipicu kasus id=294 yang transkripnya "Terima kasih." padahal label Makian.
# TERNYATA audio id=294 itu speech ASLI ("dasar tolol") yang Whisper SALAH DENGAR
# jadi mirip boilerplate -- bukan halusinasi dari noise. Threshold 0.45 + gate frasa
# itu malah NUTUP deteksi bullying asli (transkrip salah, tapi label classifier-nya
# benar). Revert total ke 0.6 tanpa gate frasa -- lebih aman salah TRANSKRIP daripada
# salah nutup LABEL bullying asli. Jangan diulang tanpa dengerin audio aslinya dulu
# via /audio/{filename} buat verifikasi itu beneran noise atau speech asli.
NO_SPEECH_PROB_THRESHOLD = 0.6
AVG_LOGPROB_THRESHOLD = -1.0
COMPRESSION_RATIO_THRESHOLD = 2.4
MIN_CONFIDENCE_THRESHOLD = 0.3

# .Placeholder KOSMETIK doang, TIDAK PERNAH pengaruhi pred_label/filtered_reason --
# beda dari BOILERPLATE_HALLUCINATIONS yang direvert di atas (itu salah karena ikut
# nutup label). Whisper sering ngeluarin frasa umum ini walau bukan cuma dari noise
# murni (bisa juga salah dengar ucapan pendek, mis. id=294 "dasar tolol"->"Terima
# kasih."). Classifier tetap jalan pakai teks ASLI (text_clean) buat TF-IDF SEBELUM
# placeholder ini diterapkan -- ini cuma ganti string yang DITAMPILKAN di paling akhir.
COMMON_MISHEARD_PHRASES = {
    "terima kasih",
    "terima kasih kerana menonton",
    "terima kasih sudah menonton",
    "terima kasih telah menonton",
    "terima kasih banyak",
    "subscribe",
    "jangan lupa subscribe",
    "like and subscribe",
    "sampai jumpa",
}

_knn_model = None
_tfidf_vectorizer = None
_tfidf_svd = None
_scaler_mfcc = None
_scaler_tfidf_svd = None
_label_encoder = None
_feature_weights = None
_whisper_model = None


def load_artifacts():
    global _knn_model, _tfidf_vectorizer, _tfidf_svd, _scaler_mfcc
    global _scaler_tfidf_svd, _label_encoder, _feature_weights, _whisper_model

    _knn_model = joblib.load(os.path.join(MODEL_DIR, "knn_model_v3.joblib"))
    _tfidf_vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    _tfidf_svd = joblib.load(os.path.join(MODEL_DIR, "tfidf_svd.joblib"))
    _scaler_mfcc = joblib.load(os.path.join(MODEL_DIR, "scaler_mfcc.joblib"))
    _scaler_tfidf_svd = joblib.load(os.path.join(MODEL_DIR, "scaler_tfidf_svd.joblib"))
    _label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))

    with open(os.path.join(MODEL_DIR, "feature_weights.json")) as f:
        _feature_weights = json.load(f)

    # faster-whisper (bukan openai-whisper) -- dari benchmark 2026-08-11
    # (compare_backend_classification.py): akurasi klasifikasi akhir 86% vs 82%
    # openai-whisper di sample 50 file yang sama, DAN ~1.5x lebih cepat. language="id"
    # (bukan "su" -- "su" menang di similarity teks doang tapi KALAH di akurasi
    # klasifikasi akhir, lihat whisper_local_test/results/). int8 quantization di CPU.
    _whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

    print("Semua artifact model berhasil dimuat.")


def extract_mfcc_features(filepath, n_mfcc=N_MFCC, sr=SAMPLE_RATE):
    y, _ = librosa.load(filepath, sr=sr, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    feats = []
    for feat_matrix in [mfcc, delta, delta2]:
        feats.append(feat_matrix.mean(axis=1))
        feats.append(feat_matrix.std(axis=1))

    return np.concatenate(feats)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def transcribe_audio(filepath):
    # vad_filter=True WAJIB ADA -- ini yang bikin gate anti-halusinasi tetap kuat di
    # faster-whisper (audio non-speech di-strip SEBELUM masuk decoder, jadi nggak
    # sempat "ngarang" teks kayak "Terima kasih..." dari noise; segments kosong ->
    # fallback no_speech_prob=1.0 di bawah). Divalidasi di whisper_local_test/
    # test_hallucination_gate.py (2026-08-11) pakai audio sintetis non-speech.
    segments, _info = _whisper_model.transcribe(
        filepath, language="id", beam_size=5, vad_filter=True
    )
    segments = list(segments)
    if segments:
        text = " ".join(s.text.strip() for s in segments).strip()
        no_speech_prob = sum(s.no_speech_prob for s in segments) / len(segments)
        avg_logprob = sum(s.avg_logprob for s in segments) / len(segments)
        compression_ratio = sum(s.compression_ratio for s in segments) / len(segments)
    else:
        text = ""
        no_speech_prob = 1.0
        avg_logprob = 0.0        # netral — is_no_speech sudah pasti True lewat no_speech_prob
        compression_ratio = 1.0  # netral — idem
    return text, no_speech_prob, avg_logprob, compression_ratio


def predict(filepath):
    if _knn_model is None:
        raise RuntimeError("Model belum di-load. Panggil load_artifacts() dulu saat startup server.")

    mfcc_vec = extract_mfcc_features(filepath).reshape(1, -1)
    mfcc_scaled = _scaler_mfcc.transform(mfcc_vec)

    transcript, no_speech_prob, avg_logprob, compression_ratio = transcribe_audio(filepath)
    text_clean = clean_text(transcript)

    tfidf_vec = _tfidf_vectorizer.transform([text_clean]).toarray()
    tfidf_svd_vec = _tfidf_svd.transform(tfidf_vec)
    tfidf_scaled = _scaler_tfidf_svd.transform(tfidf_svd_vec)

    w_mfcc = _feature_weights["w_mfcc"]
    w_tfidf = _feature_weights["w_tfidf"]

    fused = np.hstack([mfcc_scaled * w_mfcc, tfidf_scaled * w_tfidf])

    pred_encoded = _knn_model.predict(fused)[0]
    pred_label = _label_encoder.inverse_transform([pred_encoded])[0]

    if hasattr(_knn_model, "predict_proba"):
        proba = _knn_model.predict_proba(fused)[0]
        confidence = float(np.max(proba))
    else:
        confidence = None

    is_no_speech = no_speech_prob >= NO_SPEECH_PROB_THRESHOLD or not text_clean
    is_hallucinated = (
        avg_logprob < AVG_LOGPROB_THRESHOLD
        or compression_ratio > COMPRESSION_RATIO_THRESHOLD
    )
    is_low_confidence = confidence is not None and confidence < MIN_CONFIDENCE_THRESHOLD

    filtered_reason = None
    if is_no_speech:
        pred_label = "Normal"
        filtered_reason = "no_speech"
        # .Whisper sering ngarang teks boilerplate ("Terima kasih...") dari audio
        # senyap/noise murni -- teks itu nol nilai diagnostiknya (bukan cerminan isi
        # audio), jadi diganti placeholder biar nggak nyampah di dashboard/riwayat.
        # File audio ASLI tetap tersimpan & playable via /audio/{filename} buat
        # verifikasi manual kalau perlu -- yang diganti cuma teks halusinasinya.
        transcript = "noise"
    elif is_hallucinated:
        pred_label = "Normal"
        filtered_reason = "hallucinated_transcript"
    elif is_low_confidence:
        pred_label = "Normal"
        filtered_reason = "low_confidence"

    # .Kosmetik doang -- pred_label/filtered_reason SUDAH final di atas, ini nggak
    # ikut ngubah apa pun soal klasifikasi. text_clean != "noise" biar nggak dobel
    # placeholder buat kasus is_no_speech yang udah diganti duluan.
    if text_clean in COMMON_MISHEARD_PHRASES and transcript != "noise":
        transcript = "[transkrip tidak jelas]"

    return {
        "label": pred_label,
        "confidence": confidence,
        "filtered_reason": filtered_reason,
        "transcript": transcript,
        "no_speech_prob": round(no_speech_prob, 3),
        "avg_logprob": round(avg_logprob, 3),
        "compression_ratio": round(compression_ratio, 3),
    }
