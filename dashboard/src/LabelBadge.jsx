export const LABEL_COLOR = {
  Normal: 'var(--status-good)',
  Ejekan: 'var(--series-1)',
  Ancaman: 'var(--series-2)',
  Makian: 'var(--series-3)',
  Pengucilan: 'var(--series-5)',
}

export function LabelBadge({ label }) {
  const color = LABEL_COLOR[label] || 'var(--text-muted)'
  return (
    <span className="badge">
      <span className="badge-dot" style={{ background: color }} />
      {label}
    </span>
  )
}
