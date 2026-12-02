import type { NormalizedConfig, NormalizedDocument } from '../bridge/normalize'

interface Props {
  config: NormalizedConfig | null
  document: NormalizedDocument | null
  processing: boolean
  labMode: boolean
}

/** Barre d'état réduite : moteur, mode du prochain traitement, avertissements. */
export function StatusBar({ config, document, processing, labMode }: Props) {
  const warnings = document?.audit.warnings.length ?? 0
  return (
    <footer className="statusbar" aria-label="État du poste">
      <span><span className="status-dot" aria-hidden="true" /> {processing ? 'Traitement en cours' : 'Moteur prêt'}</span>
      <span>Prochain traitement : {config?.mode === 'irreversible' ? 'irréversible' : 'réversible'}</span>
      {labMode && <span>Laboratoire : {config?.detection_strategy ?? '—'}</span>}
      <span className="status-right" title={warnings > 0 ? document?.audit.warnings.join('\n') : undefined}>
        {warnings > 0 ? `${warnings} avertissement(s)` : 'Aucun avertissement'}
      </span>
    </footer>
  )
}
