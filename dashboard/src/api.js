const API_BASE = import.meta.env.VITE_API_BASE || `http://${window.location.hostname}:8000`

async function getJSON(path) {
  const res = await fetch(`${API_BASE}${path}`)
  if (!res.ok) throw new Error(`${path} -> ${res.status}`)
  return res.json()
}

export function getHistory({ label, limit = 100 } = {}) {
  const params = new URLSearchParams()
  if (label) params.set('label', label)
  params.set('limit', String(limit))
  return getJSON(`/history?${params.toString()}`)
}

export function getStats() {
  return getJSON('/detection-stats')
}

export async function predictAudio(blob, filename, deviceId) {
  const form = new FormData()
  form.append('file', blob, filename)
  if (deviceId) form.append('device_id', deviceId)

  const res = await fetch(`${API_BASE}/predict`, { method: 'POST', body: form })
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.error || `/predict -> ${res.status}`)
  }
  return res.json()
}

export function getAudioUrl(filename) {
  return `${API_BASE}/audio/${encodeURIComponent(filename)}`
}

export { API_BASE }
