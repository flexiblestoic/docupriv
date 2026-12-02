export function formatBytes(size: number): string {
  if (!Number.isFinite(size) || size < 0) return 'Taille inconnue'
  if (size < 1024) return `${size} o`
  if (size < 1024 * 1024) return `${Math.max(1, Math.round(size / 1024))} Ko`
  return `${(size / (1024 * 1024)).toFixed(1)} Mo`
}

export function formatDocumentTitle(filename: string): string {
  const stem = filename.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim()
  if (!stem) return filename || 'Document'
  return stem.charAt(0).toUpperCase() + stem.slice(1)
}

export function formatPercent(probability: number | null, fallback = '—'): string {
  if (probability === null || !Number.isFinite(probability)) return fallback
  return `${Math.round(probability * 100)} %`
}
