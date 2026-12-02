import { useState } from 'react'
import { Button } from './ui/button'
import { Modal } from './Modal'

interface Props {
  open: boolean
  busy: boolean
  error: string
  onChooseFolder: () => Promise<string | null>
  onSubmit: (name: string, path: string) => void
  onClose: () => void
}

export function ProjectDialog({ open, busy, error, onChooseFolder, onSubmit, onClose }: Props) {
  const [name, setName] = useState('')
  const [path, setPath] = useState('')
  const [folderError, setFolderError] = useState('')

  const choose = async () => {
    setFolderError('')
    try {
      const selected = await onChooseFolder()
      if (selected) setPath(selected)
      else setFolderError('Sélection native indisponible dans ce navigateur : saisissez le chemin du dossier.')
    } catch {
      setFolderError('Sélection native indisponible dans ce navigateur : saisissez le chemin du dossier.')
    }
  }

  return (
    <Modal open={open} label="Nouveau projet" onClose={onClose} dismissible={!busy}>
      <h2>Nouveau projet</h2>
      <p>DocuPriv créera les dossiers <code>input</code> et <code>output</code> dans le dossier choisi.</p>
      <form
        className="modal-form"
        onSubmit={event => {
          event.preventDefault()
          onSubmit(name.trim(), path.trim())
        }}
      >
        <label>Nom du projet<input value={name} onChange={event => setName(event.target.value)} placeholder="Dossier de démonstration" required /></label>
        <label>Dossier du projet<input value={path} onChange={event => setPath(event.target.value)} placeholder="/chemin/vers/dossier" required /></label>
        <div className="modal-actions">
          <Button variant="secondary" type="button" onClick={() => void choose()} disabled={busy}>Choisir</Button>
          <Button type="submit" disabled={busy || !name.trim() || !path.trim()}>Créer le projet</Button>
        </div>
        {(folderError || error) && <p className="inline-error" role="alert">{folderError || error}</p>}
      </form>
    </Modal>
  )
}
