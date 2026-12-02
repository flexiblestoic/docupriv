import { useEffect, useState } from 'react'
import type { NormalizedReviewItem } from '../bridge/normalize'
import { ENTITY_LABELS, entityLabel } from '../lib/entityLabels'
import { formatPercent } from '../lib/format'
import { Button } from './ui/button'

export interface ArbitrationItem extends NormalizedReviewItem {
  kind: 'suspicion' | 'heatmap'
}

interface Props {
  items: ArbitrationItem[]
  labels: Record<string, string>
  pageSize?: number
  onLabel: (text: string, label: string) => void
  onDecide: (item: ArbitrationItem, action: 'mask' | 'ignore') => void
}

export function ArbitrationQueue({ items, labels, pageSize = 40, onLabel, onDecide }: Props) {
  const [visibleCount, setVisibleCount] = useState(pageSize)
  useEffect(() => setVisibleCount(pageSize), [items, pageSize])
  if (items.length === 0) return <p className="panel-empty">Aucun passage à arbitrer pour ce document.</p>
  const visible = items.slice(0, visibleCount)

  return (
    <div className="arbitration-queue">
      <div className="panel-heading">
        <span>À arbitrer</span>
        <span className="badge">{items.length} passage(s)</span>
      </div>
      {visible.map((item, index) => (
        <div key={`${item.kind}-${item.text}-${item.start ?? 'na'}-${index}`} className={`review-alert${item.kind === 'heatmap' ? ' heat' : ''}`}>
          <span>
            <strong>{item.text}</strong>
            <small>{item.kind === 'suspicion' ? 'Suspicion' : 'Doute modèle'} · {entityLabel(item.label)} · {formatPercent(item.probability, 'probabilité inconnue')}{item.reason ? ` · ${item.reason}` : ''}</small>
          </span>
          <select className="review-category" aria-label={`Catégorie pour ${item.text}`} value={labels[item.text] ?? item.label} onChange={event => onLabel(item.text, event.target.value)}>
            {ENTITY_LABELS.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
          </select>
          <span className="panel-actions">
            <Button variant="secondary" onClick={() => onDecide(item, 'mask')}>Masquer</Button>
            <Button variant="ghost" onClick={() => onDecide(item, 'ignore')}>Ignorer</Button>
          </span>
        </div>
      ))}
      {items.length > visible.length && (
        <Button variant="secondary" onClick={() => setVisibleCount(count => count + pageSize)}>
          Afficher {Math.min(pageSize, items.length - visible.length)} passage(s) supplémentaire(s)
        </Button>
      )}
    </div>
  )
}
