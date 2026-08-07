const API_BASE = import.meta.env.VITE_API_BASE || `http://${window.location.hostname}:8000`

async function getJSON(path) {
  const res = await fetch(`${API_BASE}${path}`)
  if (!res.ok) throw new Error(`${path} -> ${res.status}`)
  return res.json()
}

// .input datetime-local ("YYYY-MM-DDTHH:mm") tidak punya detik — tambahkan
// batas detik eksplisit biar filter "sampai" ikut mencakup seluruh menit itu
function toRangeStart(localValue) {
  return localValue ? `${localValue}:00` : undefined
}
function toRangeEnd(localValue) {
  return localValue ? `${localValue}:59.999999` : undefined
}

export function getHistory({ label, startDate, endDate, limit = 100 } = {}) {
  const params = new URLSearchParams()
  if (label) params.set('label', label)
  const start = toRangeStart(startDate)
  const end = toRangeEnd(endDate)
  if (start) params.set('start_date', start)
  if (end) params.set('end_date', end)
  params.set('limit', String(limit))
  return getJSON(`/history?${params.toString()}`)
}

export function getStats({ startDate, endDate } = {}) {
  const params = new URLSearchParams()
  const start = toRangeStart(startDate)
  const end = toRangeEnd(endDate)
  if (start) params.set('start_date', start)
  if (end) params.set('end_date', end)
  const qs = params.toString()
  return getJSON(qs ? `/detection-stats?${qs}` : '/detection-stats')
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
