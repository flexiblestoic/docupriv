import { useEffect, useState } from 'react'
import { ENTITY_LABELS, entityLabel } from '../lib/entityLabels'
import { formatPercent } from '../lib/format'
import type { ArbitrationItem } from './ArbitrationQueue'
import { Button } from './ui/button'

export interface PopoverPosition {
  x: number
  y: number
}

function PopoverCard({ x, y, title, onClose, children }: PopoverPosition & { title: string; onClose: () => void; children: React.ReactNode }) {
  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    const handlePointer = (event: MouseEvent) => {
      if (!(event.target as HTMLElement).closest?.('.floating-card')) onClose()
    }
    document.addEventListener('keydown', handleKey)
    document.addEventListener('mousedown', handlePointer)
    return () => {
      document.removeEventListener('keydown', handleKey)
      document.removeEventListener('mousedown', handlePointer)
    }
  }, [onClose])

  return (
    <div className="floating-card" role="dialog" aria-label={title} style={{ left: Math.min(Math.max(8, x), Math.max(8, window.innerWidth - 360)), top: Math.min(Math.max(8, y), Math.max(8, window.innerHeight - 260)) }}>
      <div className="popover-header"><span>{title}</span><Button variant="ghost" aria-label="Fermer" onClick={onClose}>✕</Button></div>
      <div className="popover-body">{children}</div>
    </div>
  )
}

export function SelectionPopover({ text, position, busy, onMask, onIgnore, onClose }: { text: string; position: PopoverPosition; busy: boolean; onMask: (label: string) => void; onIgnore: (label: string) => void; onClose: () => void }) {
  const [label, setLabel] = useState('CUSTOM')
  return (
    <PopoverCard x={position.x} y={position.y} title={`Sélection : « ${text.slice(0, 24)}${text.length > 24 ? '…' : ''} »`} onClose={onClose}>
      <label>Catégorie
        <select value={label} onChange={event => setLabel(event.target.value)}>
          {ENTITY_LABELS.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
        </select>
      </label>
      <div className="popover-row">
        <Button disabled={busy} onClick={() => onMask(label)}>Masquer partout</Button>
        <Button variant="secondary" disabled={busy} onClick={() => onIgnore(label)}>Ne pas anonymiser</Button>
      </div>
    </PopoverCard>
  )
}

export function PillPopover({ token, original, label, position, busy, onChangeCategory, onRemove, onClose }: { token: string; original: string | null; label: string; position: PopoverPosition; busy: boolean; onChangeCategory: (original: string, label: string) => void; onRemove: (original: string) => void; onClose: () => void }) {
  const [category, setCategory] = useState(label)
  return (
    <PopoverCard x={position.x} y={position.y} title={`Élément (${token})`} onClose={onClose}>
      <p>Original : {original ? `« ${original} »` : 'non disponible dans l’audit.'}</p>
      <label>Changer la catégorie
        <select value={category} onChange={event => setCategory(event.target.value)} disabled={!original}>
          {ENTITY_LABELS.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
        </select>
      </label>
      <div className="popover-row">
        <Button disabled={busy || !original} onClick={() => original && onChangeCategory(original, category)}>Appliquer</Button>
        <Button variant="danger" disabled={busy || !original} onClick={() => original && onRemove(original)}>Retirer l’anonymisation</Button>
      </div>
      {!original && <p className="panel-empty">La correspondance chiffrée ne permet pas de retrouver l’original depuis ce résumé.</p>}
    </PopoverCard>
  )
}

export function HeatPopover({ item, position, busy, onMask, onIgnore, onClose }: { item: ArbitrationItem; position: PopoverPosition; busy: boolean; onMask: (label: string) => void; onIgnore: (label: string) => void; onClose: () => void }) {
  const [label, setLabel] = useState(item.label)
  return (
    <PopoverCard x={position.x} y={position.y} title={`${item.kind === 'suspicion' ? 'Suspicion' : 'Doute modèle'} : ${item.text}`} onClose={onClose}>
      <p>{entityLabel(item.label)} · {formatPercent(item.probability, 'probabilité inconnue')}{item.reason ? ` · ${item.reason}` : ''}</p>
      <label>Catégorie
        <select value={label} onChange={event => setLabel(event.target.value)}>
          {ENTITY_LABELS.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
        </select>
      </label>
      <div className="popover-row">
        <Button disabled={busy} onClick={() => onMask(label)}>Masquer</Button>
        <Button variant="secondary" disabled={busy} onClick={() => onIgnore(label)}>Ignorer</Button>
      </div>
    </PopoverCard>
  )
}
