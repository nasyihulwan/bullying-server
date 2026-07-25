import { useEffect, useRef, useState } from 'react'
import { predictAudio } from './api'
import { LabelBadge } from './LabelBadge'

const MIME_CANDIDATES = ['audio/webm', 'audio/ogg', 'audio/mp4']

function pickMimeType() {
  if (typeof MediaRecorder === 'undefined') return null
  return MIME_CANDIDATES.find((type) => MediaRecorder.isTypeSupported(type)) || ''
}

function extFromMime(mime) {
  if (mime.includes('webm')) return 'webm'
  if (mime.includes('ogg')) return 'ogg'
  if (mime.includes('mp4')) return 'm4a'
  return 'webm'
}

export default function RecordPanel() {
  const [phase, setPhase] = useState('idle') // idle | recording | ready | sending | done | error
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [audioUrl, setAudioUrl] = useState(null)

  const mediaRecorderRef = useRef(null)
  const chunksRef = useRef([])
  const streamRef = useRef(null)
  const blobRef = useRef(null)
  const filenameRef = useRef(null)
  const timerRef = useRef(null)

  const micSupported = typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia

  useEffect(() => {
    return () => {
      clearInterval(timerRef.current)
      streamRef.current?.getTracks().forEach((t) => t.stop())
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function resetToIdle() {
    if (audioUrl) URL.revokeObjectURL(audioUrl)
    blobRef.current = null
    filenameRef.current = null
    setAudioUrl(null)
    setResult(null)
    setError(null)
    setPhase('idle')
  }

  async function startRecording() {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream

      const mimeType = pickMimeType()
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream)
      chunksRef.current = []

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data)
      }
      recorder.onstop = () => {
        const usedMime = recorder.mimeType || 'audio/webm'
        const blob = new Blob(chunksRef.current, { type: usedMime })
        blobRef.current = blob
        filenameRef.current = `rekaman_${Date.now()}.${extFromMime(usedMime)}`
        setAudioUrl(URL.createObjectURL(blob))
        setPhase('ready')
        streamRef.current?.getTracks().forEach((t) => t.stop())
      }

      mediaRecorderRef.current = recorder
      recorder.start()
      setElapsed(0)
      setPhase('recording')
      timerRef.current = setInterval(() => setElapsed((s) => s + 1), 1000)
    } catch (e) {
      setError(e.message || 'Gagal mengakses mikrofon')
      setPhase('error')
    }
  }

  function stopRecording() {
    clearInterval(timerRef.current)
    mediaRecorderRef.current?.stop()
  }

  function handleFileChange(e) {
    const file = e.target.files?.[0]
    if (!file) return
    if (audioUrl) URL.revokeObjectURL(audioUrl)
    blobRef.current = file
    filenameRef.current = file.name
    setAudioUrl(URL.createObjectURL(file))
    setResult(null)
    setError(null)
    setPhase('ready')
    e.target.value = ''
  }

  async function sendForPrediction() {
    if (!blobRef.current) return
    setPhase('sending')
    setError(null)
    try {
      const res = await predictAudio(blobRef.current, filenameRef.current)
      setResult(res)
      setPhase('done')
    } catch (e) {
      setError(e.message || 'Gagal kirim ke server')
      setPhase('error')
    }
  }

  return (
    <section className="panel">
      <h2>Tes Manual</h2>
      <p className="subtitle record-subtitle">
        Rekam suara langsung atau upload file audio buat coba model tanpa nunggu device.
      </p>

      {error && <div className="error-banner">{error}</div>}

      <div className="record-controls">
        {micSupported && phase !== 'recording' && phase !== 'sending' && (
          <button className="btn btn-primary" onClick={startRecording}>
            ● Rekam
          </button>
        )}

        {phase === 'recording' && (
          <button className="btn btn-recording" onClick={stopRecording}>
            ■ Stop ({elapsed}s)
          </button>
        )}

        {!micSupported && (
          <span className="muted">
            Rekam mic butuh HTTPS atau localhost — pakai upload file aja di bawah.
          </span>
        )}

        <label className="btn btn-secondary file-btn">
          Upload File Audio
          <input type="file" accept="audio/*" onChange={handleFileChange} hidden />
        </label>
      </div>

      {audioUrl && (phase === 'ready' || phase === 'sending' || phase === 'done') && (
        <div className="record-preview">
          <audio src={audioUrl} controls />
          <div className="record-preview-actions">
            {phase === 'ready' && (
              <>
                <button className="btn btn-primary" onClick={sendForPrediction}>
                  Kirim ke Server
                </button>
                <button className="btn btn-ghost" onClick={resetToIdle}>
                  Rekam Ulang
                </button>
              </>
            )}
            {phase === 'sending' && <span className="muted">Memproses...</span>}
            {phase === 'done' && (
              <button className="btn btn-ghost" onClick={resetToIdle}>
                Tes Lagi
              </button>
            )}
          </div>
        </div>
      )}

      {phase === 'done' && result && (
        <div className="record-result">
          <LabelBadge label={result.label} />
          <span className="record-result-confidence">
            {result.confidence != null ? `${Math.round(result.confidence * 100)}%` : '—'}
          </span>
          <span className="record-result-transcript">
            {result.transcript || <span className="muted">(kosong)</span>}
          </span>
        </div>
      )}
    </section>
  )
}
