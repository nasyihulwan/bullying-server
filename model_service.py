import os
import re
import json
import numpy as np
import librosa
import joblib
import whisper

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model_artifacts")
SAMPLE_RATE = 16000
N_MFCC = 13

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

    # "base" dipilih untuk keseimbangan kecepatan di CPU laptop saat inference real-time.
    # Ganti ke "small" kalau akurasi transkripsi Sunda/ID-Gaul kurang memadai dan latency
    # masih bisa ditoleransi.
    _whisper_model = whisper.load_model("base")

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
    result = _whisper_model.transcribe(filepath, language="id", fp16=False)
    return result["text"].strip()


def predict(filepath):
    if _knn_model is None:
        raise RuntimeError("Model belum di-load. Panggil load_artifacts() dulu saat startup server.")

    mfcc_vec = extract_mfcc_features(filepath).reshape(1, -1)
    mfcc_scaled = _scaler_mfcc.transform(mfcc_vec)

    transcript = transcribe_audio(filepath)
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

    return {
        "label": pred_label,
        "confidence": confidence,
        "transcript": transcript
    }
