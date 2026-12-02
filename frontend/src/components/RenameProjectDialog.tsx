import { useEffect, useState } from 'react'
import { Button } from './ui/button'
import { Modal } from './Modal'

interface Props {
  open: boolean
  currentName: string
  busy: boolean
  error: string
  onSubmit: (name: string) => void
  onClose: () => void
}

export function RenameProjectDialog({ open, currentName, busy, error, onSubmit, onClose }: Props) {
  const [name, setName] = useState(currentName)
  useEffect(() => { if (open) setName(currentName) }, [open, currentName])

  return (
    <Modal open={open} label="Renommer le projet" onClose={onClose} dismissible={!busy}>
      <h2>Renommer le projet</h2>
      <p>Seul le nom affiché change : les dossiers sur le disque ne sont pas modifiés.</p>
      <form className="modal-form" onSubmit={event => { event.preventDefault(); onSubmit(name.trim()) }}>
        <label>Nouveau nom<input value={name} onChange={event => setName(event.target.value)} maxLength={80} required autoFocus /></label>
        <div className="modal-actions">
          <Button variant="secondary" type="button" onClick={onClose} disabled={busy}>Annuler</Button>
          <Button type="submit" disabled={busy || !name.trim() || name.trim() === currentName}>Renommer</Button>
        </div>
        {error && <p className="inline-error" role="alert">{error}</p>}
      </form>
    </Modal>
  )
}
