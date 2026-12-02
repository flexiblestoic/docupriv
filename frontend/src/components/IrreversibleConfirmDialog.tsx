import { useEffect, useState } from 'react'
import { Button } from './ui/button'
import { Modal } from './Modal'

interface Props {
  open: boolean
  filename: string
  busy: boolean
  onConfirm: () => void
  onCancel: () => void
  /** `process` : traitement en mode irréversible ; `export` : export « Version définitive ». */
  variant?: 'process' | 'export'
}

function redactedName(filename: string): string {
  const stem = filename.replace(/\.[^.]+$/, '') || 'document'
  return `${stem}.redacted.md`
}

/**
 * Confirmation du traitement irréversible (étape 4b, tranche 2) :
 * elle énumère ce qui est perdu et exige une case « j'ai compris » avant
 * l'action nommée, au lieu d'un simple « Continuer ? ».
 */
export function IrreversibleConfirmDialog({ open, filename, busy, onConfirm, onCancel, variant = 'process' }: Props) {
  const exporting = variant === 'export'
  const title = exporting ? 'Exporter la version définitive ?' : 'Produire la version irréversible ?'
  const action = exporting ? 'Télécharger la version définitive' : 'Produire la version irréversible'
  const [understood, setUnderstood] = useState(false)
  useEffect(() => { if (open) setUnderstood(false) }, [open])

  return (
    <Modal open={open} label={title} onClose={onCancel} dismissible={!busy}>
      <h2>{title}</h2>
      {exporting
        ? <p>Une copie <strong>{redactedName(filename)}</strong> sera téléchargée. La version de travail réversible reste sur ce poste. Conséquences pour la copie téléchargée :</p>
        : <p>Le fichier <strong>{redactedName(filename)}</strong> sera produit (ou remplacé) avec les conséquences suivantes :</p>}
      <ul className="consequence-list">
        <li><strong>Pas de ré-identification.</strong> Aucune table de correspondance n’est conservée : personne ne pourra retrouver les noms d’origine à partir de ce fichier.</li>
        <li><strong>Jetons indistincts.</strong> Toutes les personnes deviennent <code>[REDACTED:PERSON]</code> (de même pour chaque catégorie) : le fichier ne permet plus de savoir qui est qui.</li>
        <li><strong>Pas de révélation ni d’annulation après export.</strong> Une copie exportée ou partagée ne peut plus être corrigée. Tant que le document source reste disponible, une correction faite ici produit une nouvelle version, sans effet sur les copies déjà diffusées.</li>
      </ul>
      <label className="check consequence-ack">
        <input type="checkbox" checked={understood} onChange={event => setUnderstood(event.target.checked)} disabled={busy} />
        <span>J’ai compris que cette version ne pourra pas être ré-identifiée ni annulée une fois diffusée.</span>
      </label>
      <div className="modal-actions">
        <Button variant="secondary" onClick={onCancel} disabled={busy}>Annuler</Button>
        <Button variant="danger" onClick={onConfirm} disabled={busy || !understood}>
          {busy ? 'Veuillez patienter…' : action}
        </Button>
      </div>
    </Modal>
  )
}
