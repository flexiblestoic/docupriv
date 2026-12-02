import { Button } from './ui/button'
import { Modal } from './Modal'

interface Props {
  open: boolean
  title: string
  message: string
  confirmLabel: string
  cancelLabel?: string
  danger?: boolean
  busy?: boolean
  onConfirm: () => void
  onCancel: () => void
}

export function ConfirmDialog({ open, title, message, confirmLabel, cancelLabel = 'Annuler', danger = false, busy = false, onConfirm, onCancel }: Props) {
  return (
    <Modal open={open} label={title} onClose={onCancel} dismissible={!busy}>
      <h2>{title}</h2>
      <p>{message}</p>
      <div className="modal-actions">
        <Button variant="secondary" onClick={onCancel} disabled={busy}>{cancelLabel}</Button>
        <Button variant={danger ? 'danger' : 'primary'} onClick={onConfirm} disabled={busy}>
          {busy ? 'Veuillez patienter…' : confirmLabel}
        </Button>
      </div>
    </Modal>
  )
}
