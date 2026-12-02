import { useEffect } from 'react'
import { Button } from './ui/button'

export interface Notice {
  id: number
  kind: 'info' | 'warning' | 'error'
  text: string
}

interface Props {
  notices: Notice[]
  onDismiss: (id: number) => void
}

function Toast({ notice, onDismiss }: { notice: Notice; onDismiss: (id: number) => void }) {
  useEffect(() => {
    if (notice.kind === 'error') return
    const timer = window.setTimeout(() => onDismiss(notice.id), notice.kind === 'warning' ? 8000 : 5500)
    return () => window.clearTimeout(timer)
  }, [notice, onDismiss])

  return (
    <div className={`toast toast-${notice.kind}`} role={notice.kind === 'error' ? 'alert' : 'status'}>
      <span>{notice.text}</span>
      <Button variant="ghost" aria-label="Fermer le message" onClick={() => onDismiss(notice.id)}>✕</Button>
    </div>
  )
}

export function Notices({ notices, onDismiss }: Props) {
  if (notices.length === 0) return null
  return (
    <div className="toasts" aria-live="polite">
      {notices.map(notice => <Toast key={notice.id} notice={notice} onDismiss={onDismiss} />)}
    </div>
  )
}
