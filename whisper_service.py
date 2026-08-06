"""
Modul transkripsi Whisper — DRAFT, testing lokal saja.
BELUM di-import ke server.py atau model_service.py yang live.
"""

from faster_whisper import WhisperModel

_whisper_model = None


def load_model(model_size: str = "small"):
    global _whisper_model
    _whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _whisper_model


def transcribe_audio(audio_path: str, language: str | None = "id"):
    if _whisper_model is None:
        raise RuntimeError("Model belum di-load. Panggil load_model() dulu.")

    segments, info = _whisper_model.transcribe(
        audio_path,
        language=language,
        beam_size=5,
        vad_filter=True,
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text, info.language, info.language_probability
