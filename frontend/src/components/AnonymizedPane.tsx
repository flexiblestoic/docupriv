import { useRef } from 'react'
import type { NormalizedDocument } from '../bridge/normalize'
import { SafeHtml, type HtmlAction } from './SafeHtml'
import { Button } from './ui/button'

interface Props {
  document: NormalizedDocument | null
  selectedFile: string
  loading: boolean
  error: string
  html: string
  onPillAction: (action: HtmlAction) => void
  /** Texte resté en clair sélectionné à la souris : ouvre la fenêtre « Sélection ». */
  onSelection: (text: string, x: number, y: number) => void
  /** La sélection touche un jeton masqué : rien à masquer, on explique pourquoi. */
  onSelectionRejected: (message: string) => void
  onRetry: () => void
}

export function AnonymizedPane({ document, selectedFile, loading, error, html, onPillAction, onSelection, onSelectionRejected, onRetry }: Props) {
  const bodyRef = useRef<HTMLDivElement>(null)

  // Sélectionner un passage resté en clair dans le résultat pour le masquer (comme dans
  // l'ancienne interface). Les jetons masqués gardent leur propre fenêtre au clic.
  const handleSelection = (event: React.MouseEvent) => {
    if ((event.target as HTMLElement).closest?.('[data-docu-action]')) return
    const selection = window.getSelection()
    const text = selection?.toString().replace(/\s+/g, ' ').trim() ?? ''
    const root = bodyRef.current
    if (!text || !root || !selection || selection.rangeCount === 0) return
    if (!root.contains(selection.anchorNode) || !root.contains(selection.focusNode)) return
    const range = selection.getRangeAt(0)
    const touchesToken = [...root.querySelectorAll('[data-docu-action]')].some(node => range.intersectsNode(node))
    if (touchesToken) {
      onSelectionRejected('Sélectionnez uniquement du texte resté en clair : la sélection contient un élément déjà masqué.')
      return
    }
    const rect = range.getBoundingClientRect()
    if (rect.width > 0 || rect.height > 0) {
      onSelection(text, Math.min(Math.max(8, rect.left), window.innerWidth - 360), Math.max(8, rect.top - 180))
    }
  }

  return (
    <article className="document-panel anonymized" aria-label="Résultat anonymisé">
      <div className="panel-heading">
        {/* Le décompte des entités masquées est dans l'en-tête du document (une seule source). */}
        <span>Anonymisé</span>
      </div>
      {!selectedFile ? (
        <p className="panel-empty">Le résultat apparaîtra après la sélection d’un document.</p>
      ) : loading ? (
        <div className="pane-loading" role="status"><span className="skeleton" />Chargement du résultat…</div>
      ) : error ? (
        <div className="pane-error" role="alert">
          <h3>Le résultat n’a pas pu être chargé</h3>
          <p>{error}</p>
          <Button variant="secondary" onClick={onRetry}>Réessayer</Button>
        </div>
      ) : !document?.hasResult ? (
        <p className="panel-empty">Lancez le traitement pour afficher le résultat.</p>
      ) : (
        <div ref={bodyRef} className="selectable-text" onMouseUp={handleSelection}>
          <SafeHtml className="markdown-body" label="Résultat anonymisé" html={html} onAction={onPillAction} />
        </div>
      )}
    </article>
  )
}
