import { useEffect, useRef, useState } from 'react'
import { getHistory, getStats, getAudioUrl } from './api'
import { LABEL_COLOR, LabelBadge } from './LabelBadge'
import RecordPanel from './RecordPanel'
import './App.css'

const LABELS = ['Normal', 'Ejekan', 'Ancaman', 'Makian', 'Pengucilan']

const FILTER_REASON_LABEL = {
  no_speech: 'Noise/senyap — Whisper menilai audio ini kemungkinan bukan ucapan',
  hallucinated_transcript: 'Transkrip dicurigai halusinasi Whisper (audio tidak jelas)',
  low_confidence: 'Classifier tidak yakin — confidence di bawah ambang batas',
}

const POLL_MS = 5000

function timeAgo(isoString) {
  const diffSec = Math.max(0, Math.floor((Date.now() - new Date(isoString).getTime()) / 1000))
  if (diffSec < 5) return 'baru saja'
  if (diffSec < 60) return `${diffSec}d lalu`
  const diffMin = Math.floor(diffSec / 60)
  if (diffMin < 60) return `${diffMin}m lalu`
  const diffHour = Math.floor(diffMin / 60)
  if (diffHour < 24) return `${diffHour}j lalu`
  return new Date(isoString).toLocaleDateString('id-ID')
}

function formatTimestamp(isoString) {
  return new Date(isoString).toLocaleString('id-ID', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

export default function App() {
  const [stats, setStats] = useState(null)
  const [history, setHistory] = useState([])
  const [labelFilter, setLabelFilter] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [error, setError] = useState(null)
  const [lastUpdated, setLastUpdated] = useState(null)
  const firstLoad = useRef(true)

  useEffect(() => {
    let cancelled = false

    async function poll() {
      try {
        const range = { startDate: dateFrom || undefined, endDate: dateTo || undefined }
        const [s, h] = await Promise.all([
          getStats(range),
          getHistory({ label: labelFilter || undefined, ...range, limit: 50 }),
        ])
        if (cancelled) return
        setStats(s)
        setHistory(h.results)
        setLastUpdated(new Date())
        setError(null)
      } catch (e) {
        if (!cancelled) setError(e.message)
      } finally {
        firstLoad.current = false
      }
    }

    poll()
    const id = setInterval(poll, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [labelFilter, dateFrom, dateTo])

  function resetDateRange() {
    setDateFrom('')
    setDateTo('')
  }

  const total = stats?.total_detections ?? 0
  const perLabel = stats?.per_label ?? {}
  const normalCount = perLabel['Normal'] ?? 0
  const flaggedCount = total - normalCount
  const maxLabelCount = Math.max(1, ...LABELS.map((l) => perLabel[l] ?? 0))

  return (
    <div className="viz-root">
      <header className="topbar">
        <div>
          <h1>Bullying Detector</h1>
          <p className="subtitle">Visualisasi hasil deteksi dari M5StickC</p>
        </div>
        <div className={`status-pill ${error ? 'status-pill--down' : 'status-pill--up'}`}>
          <span className="status-dot" />
          {error ? 'Server tidak terjangkau' : 'Live'}
          {lastUpdated && !error && (
            <span className="status-time">· update {timeAgo(lastUpdated.toISOString())}</span>
          )}
        </div>
      </header>

      {error && <div className="error-banner">Gagal fetch data: {error}</div>}

      <RecordPanel />

      <section className="panel date-range-panel">
        <div className="date-range-row">
          <label className="date-field">
            <span>Dari</span>
            <input
              type="datetime-local"
              value={dateFrom}
              max={dateTo || undefined}
              onChange={(e) => setDateFrom(e.target.value)}
            />
          </label>
          <label className="date-field">
            <span>Sampai</span>
            <input
              type="datetime-local"
              value={dateTo}
              min={dateFrom || undefined}
              onChange={(e) => setDateTo(e.target.value)}
            />
          </label>
          {(dateFrom || dateTo) && (
            <button type="button" className="date-reset-btn" onClick={resetDateRange}>
              Reset periode
            </button>
          )}
        </div>
        {(dateFrom || dateTo) && (
          <p className="date-range-hint">
            Menampilkan data {dateFrom ? `dari ${formatTimestamp(dateFrom)}` : 'dari awal'}
            {' '}
            {dateTo ? `sampai ${formatTimestamp(dateTo)}` : 'sampai sekarang'} — berlaku untuk semua statistik & riwayat di bawah.
          </p>
        )}
      </section>

      <section className="tiles">
        <div className="tile">
          <span className="tile-label">Total Deteksi</span>
          <span className="tile-value">{total}</span>
        </div>
        <div className="tile">
          <span className="tile-label">Terindikasi Bullying</span>
          <span className="tile-value tile-value--alert">{flaggedCount}</span>
        </div>
        <div className="tile">
          <span className="tile-label">Normal</span>
          <span className="tile-value" style={{ color: 'var(--status-good)' }}>{normalCount}</span>
        </div>
      </section>

      <section className="panel">
        <h2>Distribusi Label</h2>
        <div className="dist-list">
          {LABELS.map((label) => {
            const count = perLabel[label] ?? 0
            const pct = (count / maxLabelCount) * 100
            return (
              <div className="dist-row" key={label}>
                <span className="dist-name">{label}</span>
                <div className="dist-bar-track">
                  <div
                    className="dist-bar-fill"
                    style={{ width: `${pct}%`, background: LABEL_COLOR[label] }}
                  />
                </div>
                <span className="dist-count">{count}</span>
              </div>
            )
          })}
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2>Riwayat Deteksi</h2>
          <select
            className="filter-select"
            value={labelFilter}
            onChange={(e) => setLabelFilter(e.target.value)}
          >
            <option value="">Semua label</option>
            {LABELS.map((l) => (
              <option key={l} value={l}>{l}</option>
            ))}
          </select>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Waktu</th>
                <th>Device</th>
                <th>Label</th>
                <th className="num">Confidence</th>
                <th>Transkrip</th>
                <th>Audio</th>
              </tr>
            </thead>
            <tbody>
              {history.length === 0 && (
                <tr>
                  <td colSpan={6} className="empty-row">
                    {firstLoad.current ? 'Memuat...' : 'Belum ada deteksi'}
                  </td>
                </tr>
              )}
              {history.map((row) => (
                <tr key={row.id} className={row.filtered_reason ? 'row-flagged' : undefined}>
                  <td className="timestamp-cell" title={row.timestamp}>
                    <span className="timestamp-abs">{formatTimestamp(row.timestamp)}</span>
                    <span className="timestamp-rel muted">{timeAgo(row.timestamp)}</span>
                  </td>
                  <td>{row.device_id || <span className="muted">—</span>}</td>
                  <td><LabelBadge label={row.predicted_label} /></td>
                  <td className="num">
                    {row.confidence != null ? `${Math.round(row.confidence * 100)}%` : '—'}
                  </td>
                  <td className="transcript-cell">
                    {row.filtered_reason && (
                      <span
                        className="filter-badge"
                        title={FILTER_REASON_LABEL[row.filtered_reason] || row.filtered_reason}
                      >
                        ⚠ {row.filtered_reason}
                      </span>
                    )}
                    <span className="transcript" title={row.transcript || ''}>
                      {row.transcript || <span className="muted">(kosong)</span>}
                    </span>
                  </td>
                  <td className="audio-cell">
                    {row.filename ? (
                      <audio controls preload="none" src={getAudioUrl(row.filename)} />
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
