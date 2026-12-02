import { useRef, useState } from 'react'
import type { NormalizedDocument } from '../bridge/normalize'
import { formatPercent } from '../lib/format'
import { AnnotatedText } from './AnnotatedText'
import type { ArbitrationItem } from './ArbitrationQueue'
import { SafeHtml } from './SafeHtml'
import { Button } from './ui/button'

interface Props {
  document: NormalizedDocument | null
  selectedFile: string
  loading: boolean
  error: string
  /** `markdown` : Markdown formaté et surligné (par défaut) ; `annotated` : texte brut. */
  view: 'annotated' | 'markdown'
  showHeat: boolean
  showProbabilities: boolean
  heat: ArbitrationItem[]
  markdownHtml: string
  busy: boolean
  onView: (view: 'annotated' | 'markdown') => void
  onHeatAction: (item: ArbitrationItem, x: number, y: number) => void
  onSelection: (text: string, x: number, y: number) => void
  onManualMask: (text: string) => void
  onRetry: () => void
}

export function OriginalPane({ document, selectedFile, loading, error, view, showHeat, showProbabilities, heat, markdownHtml, busy, onView, onHeatAction, onSelection, onManualMask, onRetry }: Props) {
  const bodyRef = useRef<HTMLDivElement>(null)
  const [showAllProbabilities, setShowAllProbabilities] = useState(false)
  const probabilities = document?.wordProbabilities ?? []
  const visibleProbabilities = showAllProbabilities ? probabilities : probabilities.slice(0, 100)

  const handleSelection = () => {
    const selection = window.getSelection()
    const text = selection?.toString().trim() ?? ''
    if (!text || !bodyRef.current) return
    const anchor = selection?.anchorNode as Node | null
    if (anchor && !bodyRef.current.contains(anchor)) return
    try {
      const rect = selection?.getRangeAt(0).getBoundingClientRect()
      if (rect && (rect.width > 0 || rect.height > 0)) {
        onSelection(text, Math.min(Math.max(8, rect.left), window.innerWidth - 360), Math.max(8, rect.top - 180))
      }
    } catch {
      // Ignore unmeasurable selections; the manual form remains available.
    }
  }

  const ready = Boolean(selectedFile && !loading && !error && document?.originalText)

  return (
    <article className="document-panel" aria-label="Document original">
      <div className="panel-heading">
        <span>Original</span>
        {ready && (
          <button type="button" className="link-button" aria-pressed={view === 'annotated'} onClick={() => onView(view === 'markdown' ? 'annotated' : 'markdown')}>
            {view === 'markdown' ? 'Texte brut' : 'Texte formaté'}
          </button>
        )}
      </div>
      {!selectedFile ? (
        <p className="panel-empty">Sélectionnez un document pour comparer l’original et son résultat anonymisé.</p>
      ) : loading ? (
        <div className="pane-loading" role="status"><span className="skeleton" />Chargement du document…</div>
      ) : error ? (
        <div className="pane-error" role="alert">
          <h3>Le document n’a pas pu être chargé</h3>
          <p>{error}</p>
          <Button variant="secondary" onClick={onRetry}>Réessayer</Button>
        </div>
      ) : !document || !document.originalText ? (
        <p className="panel-empty">Texte original indisponible pour ce fichier.</p>
      ) : (
        <div ref={bodyRef} className="pane-body" onMouseUp={handleSelection}>
          {view === 'markdown' ? (
            <SafeHtml className="markdown-body original-formatted" label="Document original en Markdown" html={markdownHtml} />
          ) : (
            <AnnotatedText text={document.originalText} heat={heat} probabilities={probabilities} showHeat={showHeat} showProbabilities={showProbabilities} onHeatAction={onHeatAction} />
          )}
          {view === 'annotated' && showProbabilities && probabilities.length > 0 && (
            <details className="probability-details">
              <summary>Probabilités lexicales ({probabilities.length})</summary>
              <div className="probability-list">
                {visibleProbabilities.map((item, index) => (
                  <span key={`${item.text}-${item.start ?? index}`}><span>{item.text}</span><em>{formatPercent(item.probability, '—')}{item.masked ? ' 🔒' : ''}</em></span>
                ))}
              </div>
              {probabilities.length > visibleProbabilities.length && (
                <Button variant="secondary" onClick={() => setShowAllProbabilities(true)}>Afficher les {probabilities.length - visibleProbabilities.length} probabilités restantes</Button>
              )}
            </details>
          )}
        </div>
      )}
      {ready && (
        <details className="manual-add">
          <summary>Un passage n’est pas masqué ?</summary>
          <p className="panel-help">Sélectionnez-le dans le texte, ou saisissez-le ici : il sera masqué dans tout le document.</p>
          <form
            className="manual-form"
            onSubmit={event => {
              event.preventDefault()
              const form = new FormData(event.currentTarget)
              const text = String(form.get('selection') ?? '').trim()
              if (text) {
                onManualMask(text)
                event.currentTarget.reset()
              }
            }}
          >
            <input name="selection" aria-label="Texte à masquer" placeholder="Texte à masquer" required disabled={busy} />
            <Button type="submit" variant="secondary" disabled={busy}>Ajouter au masque</Button>
          </form>
        </details>
      )}
    </article>
  )
}
