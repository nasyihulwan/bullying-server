"""
Gabungin potongan-potongan audio dari continuation-send firmware (kalimat panjang
yang kena cap buffer 1.2 detik di device, dikirim sebagai beberapa file WAV terpisah
dengan utterance_id yang sama) jadi SATU audio utuh sebelum ditranskripsi.

Tanpa ini, tiap potongan ditranskripsi sendiri-sendiri -> Whisper dikasih fragmen
yang nggak selaras batas kata -> transkrip ngaco/halusinasi di potongan tengah.
"""
import io
import time
import wave

# Key: utterance_id (dari device, sama untuk semua potongan 1 "sesi ngomong").
# Value: {"chunks": [bytes pcm...], "device_id": str, "last_seen": float}
_utterance_buffers: dict[str, dict] = {}

UTTERANCE_STALE_SECONDS = 30  # .buang buffer kalau is_last nggak pernah datang
                               # (device crash/putus koneksi di tengah continuation)
PRE_SAMPLES_BYTES = 8000 * 2  # .HARUS sama persis dengan PRE_SAMPLES di firmware
                               # logic.h (8000 sample x 2 byte/sample int16)


def _extract_pcm(wav_bytes: bytes) -> bytes:
    return wav_bytes[44:]  # .buang 44-byte WAV header, sisanya PCM 16-bit mono


def _build_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm_bytes)
    return buf.getvalue()


def _cleanup_stale():
    now = time.time()
    stale = [uid for uid, buf in _utterance_buffers.items()
             if now - buf["last_seen"] > UTTERANCE_STALE_SECONDS]
    for uid in stale:
        print(f"[stitch] buang utterance stale (is_last tidak pernah datang): {uid}")
        del _utterance_buffers[uid]


def add_chunk(utterance_id: str, seq: int, wav_bytes: bytes, device_id: str | None) -> None:
    _cleanup_stale()
    pcm = _extract_pcm(wav_bytes)
    buf = _utterance_buffers.setdefault(
        utterance_id, {"chunks": [], "device_id": device_id, "last_seen": time.time()}
    )
    if seq == 1:
        buf["chunks"] = [pcm]
    else:
        # .continuation chunk: PRE_SAMPLES pertamanya duplikat ekor chunk sebelumnya
        # .(firmware isi ulang preBuf dari akhir postBuf demi kontinuitas tanpa gap,
        # .lihat BullyingDetector.ino v5.7) -- buang biar nggak dobel di hasil gabungan
        buf["chunks"].append(pcm[PRE_SAMPLES_BYTES:])
    buf["last_seen"] = time.time()


def finalize(utterance_id: str) -> bytes:
    """Gabungin semua chunk yang udah ke-buffer jadi satu WAV utuh, hapus dari buffer.
    Return WAV kosong (durasi 0) kalau utterance_id nggak ada -- pemanggil harus cek."""
    buf = _utterance_buffers.pop(utterance_id, None)
    if buf is None:
        return _build_wav(b"")
    combined_pcm = b"".join(buf["chunks"])
    return _build_wav(combined_pcm)
