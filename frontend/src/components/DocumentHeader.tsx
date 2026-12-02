import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, ChevronDown, Copy, LoaderCircle, Sparkles } from 'lucide-react'
import type { OutputMode } from '../bridge/normalize'
import { formatDocumentTitle } from '../lib/format'
import { ModeBadge } from './ModeBadge'
import { Button } from './ui/button'

interface Props {
  selectedFile: string
  /** Mode du fichier produit affiché (vide avant traitement). */
  outputMode: OutputMode
  /** Mode configuré pour le prochain traitement. */
  configMode: string
  hasResult: boolean
  maskedCount: number
  clearCount: number
  entityCount: number
  reviewCount: number
  view: 'document' | 'entities'
  processing: boolean
  exportBlocked: boolean
  onView: (view: 'document' | 'entities') => void
  onReview: () => void
  onCopy: () => void
  onProcess: () => void
  onExportWorking: () => void
  onExportDefinitive: () => void
}

/**
 * En-tête du document sur une seule bande : titre, mode et
 * compteurs, sélecteur Document / Entités, alerte « à vérifier », Copier et un
 * seul bouton principal (Anonymiser avant traitement, Exporter après).
 */
export function DocumentHeader(props: Props) {
  const { selectedFile, outputMode, configMode, hasResult, maskedCount, clearCount, entityCount, reviewCount, view, processing, exportBlocked } = props
  const [menuOpen, setMenuOpen] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!menuOpen) return
    const close = (event: MouseEvent | KeyboardEvent) => {
      if (event instanceof KeyboardEvent ? event.key === 'Escape' : !menuRef.current?.contains(event.target as Node)) setMenuOpen(false)
    }
    globalThis.document.addEventListener('mousedown', close)
    globalThis.document.addEventListener('keydown', close)
    return () => {
      globalThis.document.removeEventListener('mousedown', close)
      globalThis.document.removeEventListener('keydown', close)
    }
  }, [menuOpen])

  const blockedTitle = exportBlocked ? 'Modifications non appliquées : appliquez-les ou revenez au fichier produit.' : undefined

  return (
    <header className="doc-header">
      <div className="doc-header-title">
        <h2 title={selectedFile}>{selectedFile ? formatDocumentTitle(selectedFile) : 'Sélectionnez un document'}</h2>
        {selectedFile && (
          <div className="doc-meta">
            <span>{selectedFile}</span>
            {hasResult ? <ModeBadge mode={outputMode} scope="file" /> : <ModeBadge mode={configMode} scope="settings" />}
            {hasResult && <span>{maskedCount} entité(s) masquée(s) · {clearCount} laissée(s) en clair</span>}
          </div>
        )}
      </div>
      <div className="doc-actions">
        <div className="seg" role="group" aria-label="Affichage">
          <button type="button" aria-pressed={view === 'document'} className={view === 'document' ? 'on' : ''} onClick={() => props.onView('document')}>Document</button>
          <button type="button" aria-pressed={view === 'entities'} className={view === 'entities' ? 'on' : ''} onClick={() => props.onView('entities')} disabled={!selectedFile}>
            Entités <small>{entityCount}</small>
          </button>
        </div>
        {reviewCount > 0 && (
          <button type="button" className="btn-warn" onClick={props.onReview} title={`${reviewCount} passage(s) sont peut-être des informations personnelles non masquées`}>
            <AlertTriangle size={14} aria-hidden="true" /> {reviewCount} à vérifier
          </button>
        )}
        <span className="sep" aria-hidden="true" />
        <Button variant="secondary" onClick={props.onCopy} disabled={!hasResult || exportBlocked} title={blockedTitle}><Copy size={14} aria-hidden="true" /> Copier</Button>
        {!hasResult ? (
          <Button onClick={props.onProcess} disabled={!selectedFile || processing}>
            {processing ? <><LoaderCircle size={15} className="spin" aria-hidden="true" /> Traitement…</> : <><Sparkles size={15} aria-hidden="true" /> Anonymiser</>}
          </Button>
        ) : (
          <div className="export-wrap" ref={menuRef}>
            <Button aria-haspopup="menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(value => !value)} disabled={exportBlocked} title={blockedTitle}>
              Exporter <ChevronDown size={14} aria-hidden="true" />
            </Button>
            {menuOpen && (
              <div className="pop-menu export-menu" role="menu">
                <button type="button" role="menuitem" onClick={() => { setMenuOpen(false); props.onExportWorking() }}>
                  Version de travail
                  <small>{outputMode === 'irreversible' ? 'Ce fichier est déjà irréversible.' : 'Réversible : les jetons pourront être ré-identifiés sur ce poste.'}</small>
                </button>
                <hr />
                <button type="button" role="menuitem" className="danger" onClick={() => { setMenuOpen(false); props.onExportDefinitive() }}>
                  Version définitive…
                  <small>Irréversible : aucun retour possible, confirmation demandée.</small>
                </button>
                <hr />
                <button type="button" role="menuitem" onClick={() => { setMenuOpen(false); props.onProcess() }} disabled={processing}>
                  Relancer l’anonymisation
                  <small>Retraite le document avec les réglages actuels.</small>
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </header>
  )
}
