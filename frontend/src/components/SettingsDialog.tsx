import { useEffect, useState, type ReactNode } from 'react'
import type { NormalizedConfig } from '../bridge/normalize'
import { ENTITY_LABELS } from '../lib/entityLabels'
import { Button } from './ui/button'
import { Modal } from './Modal'

// CUSTOM (manual selections) is always masked, so it has no checkbox.
const MASKABLE_TYPES = ENTITY_LABELS.filter(option => option.value !== 'CUSTOM')

interface Props {
  open: boolean
  config: NormalizedConfig | null
  busy: boolean
  error: string
  /** Additional fields (laboratory edition), rendered inside the form. */
  extraSection?: ReactNode
  /** Additional settings read from the submitted form; `null` sends only the essentials. */
  extraPayload?: (form: FormData) => Record<string, unknown> | null
  onSubmit: (payload: Record<string, unknown>) => void
  onClose: () => void
}

export function SettingsDialog({ open, config, busy, error, extraSection, extraPayload, onSubmit, onClose }: Props) {
  const [mode, setMode] = useState(String(config?.mode ?? 'reversible'))
  const [tokenScope, setTokenScope] = useState(String(config?.token_scope ?? 'document'))

  useEffect(() => {
    if (open) {
      setMode(String(config?.mode ?? 'reversible'))
      setTokenScope(String(config?.token_scope ?? 'document'))
    }
  }, [open, config])

  if (!config) return null
  const activeEntityTypes = new Set(config.entity_types.length > 0 ? config.entity_types : MASKABLE_TYPES.map(option => option.value))

  return (
    <Modal open={open} label="Réglages de détection" onClose={onClose} dismissible={!busy}>
      <h2>Réglages de détection</h2>
      <p>Toute modification est enregistrée localement et appliquée au prochain traitement.</p>
      <form
        className="modal-form settings-form"
        onSubmit={event => {
          event.preventDefault()
          const form = new FormData(event.currentTarget)
          const essentials: Record<string, unknown> = {
            ...config,
            mode: String(form.get('mode')),
            token_scope: String(form.get('token_scope')),
            language: String(form.get('language')),
            entity_types: MASKABLE_TYPES.map(option => option.value).filter(value => form.get(`entity-${value}`) === 'on'),
          }
          const extra = extraPayload?.(form) ?? null
          onSubmit(extra ? { ...essentials, ...extra } : essentials)
        }}
      >
        <h3 className="settings-section">Essentiels</h3>
        <fieldset>
          <legend>Types d’entités masqués</legend>
          <p className="panel-help">
            Un type décoché reste détecté mais apparaît en clair dans le fichier produit. Par défaut, seules les fonctions (« Gérant », « Avocat à la Cour ») restent en clair : elles aident le modèle de langage à comprendre qui fait quoi, sans révéler de nom. Chaque entité peut ensuite être masquée ou laissée en clair depuis le répertoire.
          </p>
          <div className="check-grid">
            {MASKABLE_TYPES.map(option => (
              <label key={option.value} className="check">
                <input type="checkbox" name={`entity-${option.value}`} defaultChecked={activeEntityTypes.has(option.value)} />
                <span>{option.label}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <div className="form-grid">
          <label>Mode<select name="mode" value={mode} onChange={event => setMode(event.target.value)}><option value="reversible">Réversible ([PERSON_01])</option><option value="irreversible">Irréversible ([REDACTED:PERSON])</option></select></label>
          <label>Portée des jetons<select name="token_scope" value={tokenScope} onChange={event => setTokenScope(event.target.value)}><option value="document">Document</option><option value="batch">Lot</option><option value="global">Globale</option></select></label>
          <label>Langue<select name="language" defaultValue={config.language}><option value="auto">Détection automatique</option><option value="fr">Français</option><option value="en">English</option></select></label>
        </div>
        {mode === 'irreversible' && (
          <p className="inline-warning" role="note" data-testid="warning-irreversible">
            <strong>Mode irréversible.</strong> Aucune table de correspondance n’est conservée : le fichier produit ne pourra pas être ré-identifié, et toutes les personnes y partagent le même jeton <code>[REDACTED:PERSON]</code>. Une copie exportée ou partagée ne pourra plus être corrigée.
          </p>
        )}
        {tokenScope === 'global' && (
          <p className="inline-warning" role="note" data-testid="warning-global-scope">
            <strong>Portée globale.</strong> Une même personne reçoit le même jeton dans tous les documents traités, ce qui permet de relier ses mentions d’un document à l’autre. La table des jetons globaux est conservée sur ce poste (dossier de travail), sans les noms d’origine : elle ne garde qu’une empreinte de chaque nom, calculée avec la clé locale. À réserver aux dossiers où ce lien est voulu. Sans effet en mode irréversible.
          </p>
        )}
        {extraSection}
        {error && <p className="inline-error" role="alert">{error}</p>}
        <div className="modal-actions">
          <Button variant="secondary" type="button" onClick={onClose} disabled={busy}>Fermer</Button>
          <Button type="submit" disabled={busy}>Enregistrer</Button>
        </div>
      </form>
    </Modal>
  )
}
